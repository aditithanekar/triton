"""
This file implements a CDNA4 (gfx950) Sparse multi-head Attention kernel.
Based on DeepSeekv4-Flash's TileLang implementation:
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py#L277-L368

What "sparse" means here: rather than every query attending to all `n` KV
tokens, each query attends to only `topk` of them. Those positions are chosen
upstream and handed in as `topk_idxs`; the kernel gathers just those rows and
runs a standard FlashAttention-style online softmax over the small gathered set.

Status: controlled two-buffer experiment derived from the current fast baseline.

Both matmuls run on the MFMA matrix cores (gfx950 / AMDMFMALayout v4). K and V are
staged together through LDS (async buffer_load_to_shared): V is read straight into
the PV dot layout and K^T via a transposed LDS read, so neither needs a
convert_layout. The KV LDS pool is double-buffered so the next tile's async load
overlaps the current tile's matmuls instead of draining every iteration.

Validated against a PyTorch reference and the TileLang kernel.
"""

import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async


@gluon.jit
def _consume_attention_tile(q_dot, kv_slot, acc_o, sum_exp, scores_max, offs_col, t,
                            h: gl.constexpr, topk: gl.constexpr, scale: gl.constexpr,
                            BLOCK: gl.constexpr, dot_k_layout: gl.constexpr,
                            dot_q_layout: gl.constexpr, mfma_layout: gl.constexpr,
                            V_EARLY: gl.constexpr):
    """Consume one ready KV LDS slot and update online-softmax state."""
    kv_dot = cdna4_async.load_shared_relaxed(kv_slot.permute([1, 0]), dot_k_layout)
    acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
    acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)

    if V_EARLY:
        kv_v = cdna4_async.load_shared_relaxed(kv_slot, dot_k_layout)

    mask_col = (t * BLOCK + offs_col) < topk
    acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
    acc_s = acc_s * scale
    scores_max_prev = scores_max
    scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
    scores_scale = gl.exp(scores_max_prev - scores_max)
    acc_s = gl.exp(acc_s - scores_max[:, None])
    scores_sum = gl.sum(acc_s, axis=1)
    sum_exp = sum_exp * scores_scale + scores_sum
    acc_s_cast = acc_s.to(gl.bfloat16)

    if not V_EARLY:
        kv_v = cdna4_async.load_shared_relaxed(kv_slot, dot_k_layout)

    acc_o *= scores_scale[:, None]
    acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
    acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)
    return acc_o, sum_exp, scores_max


@gluon.jit
def sparse_attn_kernel(
    # Tensors (passed as raw pointers -- Gluon has no shape/dtype metadata, so
    # every size and stride the kernel needs is passed explicitly below):
    #   q         [b, m, h, d]     queries
    #   kv        [b, n, d]        keys+values, shared across heads (MLA-style)
    #   o         [b, m, h, d]     output, same shape as q
    #   attn_sink [h]              per-head bias added to the softmax denominator
    #   topk_idxs [b, m, topk]     for each query, which KV rows to attend to
    q, kv, o, attn_sink, topk_idxs,
    # Compile-time sizes and strides (constexpr):
    stride_qb: gl.constexpr, stride_qm: gl.constexpr, stride_qh: gl.constexpr, stride_qd: gl.constexpr,
    stride_kvb: gl.constexpr, stride_kvn: gl.constexpr, stride_kvd: gl.constexpr,
    stride_ob: gl.constexpr, stride_om: gl.constexpr, stride_oh: gl.constexpr, stride_od: gl.constexpr,
    stride_topk_b: gl.constexpr, stride_topk_m: gl.constexpr, stride_topk_k: gl.constexpr,
    # Compile-time sizes (constexpr so they can size tiles / arange at compile time):
    n: gl.constexpr,       # full KV pool length
    h: gl.constexpr,       # number of heads
    d: gl.constexpr,       # head dimension
    topk: gl.constexpr,    # how many KV rows each query attends to
    scale: gl.constexpr,   # softmax temperature (typically 1/sqrt(d))
    BLOCK: gl.constexpr,   # KV rows processed per loop iteration
    NUM_BUFFERS: gl.constexpr,
    ROW_WARPS: gl.constexpr,
    COL_WARPS: gl.constexpr,
    SWIZZLE_VEC: gl.constexpr,
    SWIZZLE_PER_PHASE: gl.constexpr,
    SWIZZLE_MAX_PHASE: gl.constexpr,
    PIPELINE_VARIANT: gl.constexpr,
    V_EARLY: gl.constexpr,
    ):

    bx = gl.program_id(0)  # query position
    by = gl.program_id(1)  # batch
    bz = gl.program_id(2)  # head tile

    # num_stages = 2 # not needed yet (pipelining)
    num_blocks = tl.cdiv(topk, BLOCK)  # number of KV tiles to loop over

    # ---- layouts ----
    # `blocked` is used for plain global loads (q, kv, indices).
    # `mfma_layout` is the AMD matrix-core layout (gfx950 == version 4); the dots run on the MFMA units and their accumulators carry this layout.
    # DotOperandLayout parents point at mfma_layout, with k_width=8 for bf16.
    blocked: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [ROW_WARPS, COL_WARPS], [1, 0])
    # instr_shape=[16,16,32] is the NATIVE CDNA4 bf16 MFMA (K=32). Beats [16,16,16]
    # (the legacy "1K" intrinsic, K=16): double-K halves the MFMA-instruction count and
    # the lgkmcnt staircase feeding them (the critical path), and uses fewer registers.
    # Swept 2026-08-05: [16,16,32] fastest + lowest VGPR; [32,32,16] spills (too big).
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32],
                                                     transposed=True, warps_per_cta=[ROW_WARPS, COL_WARPS])
    dot_q_layout: gl.constexpr = gl.DotOperandLayout(parent=mfma_layout, operand_index=0, k_width=8)
    dot_k_layout: gl.constexpr = gl.DotOperandLayout(parent=mfma_layout, operand_index=1, k_width=8)

    # Layouts for LDS staging of V.
    # kv_smem_layout: how KV sits in LDS. Swizzled to avoid bank conflicts on the MFMA
    # dot-operand reads; vec MUST be >= k_width(8) or the operand is silently corrupted
    # Match the current single-buffer winner so buffer count is the intended
    # performance variable in this experiment.
    # kv_load_blocked: the blocked layout for the global->LDS load. Each thread must load a
    # 128-bit (8x bf16) contiguous chunk and the lanes must exactly cover d, so
    # threadsPerWarp = [64/(d/8), d/8]; otherwise direct-to-LDS fails to lower.
    kv_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
        SWIZZLE_VEC, SWIZZLE_PER_PHASE, SWIZZLE_MAX_PHASE, [1, 0])
    kv_load_blocked: gl.constexpr = gl.BlockedLayout([1, 8], [64 // (d // 8), d // 8], [gl.num_warps(), 1], [1, 0])

    # Running online-softmax state, carried across KV tiles:
    # The [h] vectors use SliceLayout(1, mfma_layout) so they line up with reductions
    # of the [h, BLOCK] score tile (which now carries mfma_layout) along its columns.
    acc_o = gl.zeros(shape=[h,d], dtype=gl.float32, layout=mfma_layout)
    sum_exp = gl.zeros(shape=[h], dtype=gl.float32, layout=gl.SliceLayout(1, mfma_layout))
    scores_max = gl.full(shape=[h], value=float('-inf'), dtype=gl.float32, layout=gl.SliceLayout(1, mfma_layout))

    # **later can use warp_pipeline_stage to have pipelining. but for now ignore num_stages

    # Index vectors for addressing a 2D tile
    head_indices = gl.arange(0, h, layout=gl.SliceLayout(1, blocked))   # local heads in this tile
    global_head_indices = head_indices + bz * h
    dim_indices = gl.arange(0, d, layout=gl.SliceLayout(0, blocked))   # [0, 1, ..., d-1]

    # Load this CTA's query tile [h, d] once (batch by, query position bx, all heads, all dims), then reuse it for every KV tile in the loop below.
    q_ptrs = (q + by*stride_qb + bx * stride_qm + global_head_indices[:, None]*stride_qh + dim_indices[None, :]*stride_qd)
    q_block = gl.load(q_ptrs)
    q_dot = gl.convert_layout(q_block, dot_q_layout)  # reshuffle into the dot's operand-0 layout

    # idxs is used as columns of acc_s [h, BLOCK]. offs_row indexes the kv rows (dim 0 of that tile).
    offs_col = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, mfma_layout)) # cols of acc_s tile (mfma)

    # ---- Compile-time-sized KV LDS ring ----
    # Slot t % NUM_BUFFERS owns tile t. Each slot is zeroed once because masked
    # buffer_load_to_shared lanes otherwise retain stale/uninitialized data.
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_BUFFERS, BLOCK, d], kv_smem_layout)
    for b in gl.static_range(NUM_BUFFERS):
        kv_smem.index(b).store(gl.zeros([BLOCK, d], gl.bfloat16, kv_load_blocked))
    gl.barrier()

    # Queue N-1 future tiles. The loop queues the Nth group before waiting, so
    # wait_group(N-1) completes the oldest/current tile and leaves N-1 in flight.
    v_row = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, kv_load_blocked))
    v_col = gl.arange(0, d,     layout=gl.SliceLayout(0, kv_load_blocked))
    for p in gl.static_range(NUM_BUFFERS - 1):
        v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (p*BLOCK + v_row)*stride_topk_k,
                         mask=(p*BLOCK + v_row) < topk, other=-1)
        v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
        cdna4_async.buffer_load_to_shared(kv_smem.index(p), kv + by*stride_kvb, v_offsets,
                                          mask=(v_idxs != -1)[:, None])
        cdna4_async.commit_group()

    # Loop over the topk KV rows, BLOCK at a time (one tile per iteration).
    if PIPELINE_VARIANT == 0:
        for t in range(num_blocks):
            tn = t + NUM_BUFFERS - 1
            v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (tn*BLOCK + v_row)*stride_topk_k,
                             mask=(tn*BLOCK + v_row) < topk, other=-1)
            cur = t % NUM_BUFFERS
            nxt = tn % NUM_BUFFERS
            v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd

            gl.barrier()
            cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets,
                                              mask=(v_idxs != -1)[:, None])
            cdna4_async.commit_group()
            cdna4_async.wait_group(NUM_BUFFERS - 1)

            kv_dot = cdna4_async.load_shared_relaxed(
                kv_smem.index(cur).permute([1, 0]), dot_k_layout)
            acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
            acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)
            kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout)

            mask_col = (t * BLOCK + offs_col) < topk
            acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
            acc_s = acc_s * scale
            scores_max_prev = scores_max
            scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
            scores_scale = gl.exp(scores_max_prev - scores_max)
            acc_s = gl.exp(acc_s - scores_max[:, None])
            scores_sum = gl.sum(acc_s, axis=1)
            sum_exp = sum_exp * scores_scale + scores_sum
            acc_s_cast = acc_s.to(gl.bfloat16)

            acc_o *= scores_scale[:, None]
            acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
            acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)

    elif PIPELINE_VARIANT == 1:
        # Variant A: K LDS read and QK stay in the same stage.
        for t in range(num_blocks):
            with warp_pipeline_stage("prefetch"):
                tn = t + NUM_BUFFERS - 1
                v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (tn*BLOCK + v_row)*stride_topk_k,
                                 mask=(tn*BLOCK + v_row) < topk, other=-1)
                cur = t % NUM_BUFFERS
                nxt = tn % NUM_BUFFERS
                v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
                gl.barrier()
                cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets,
                                                  mask=(v_idxs != -1)[:, None])
                cdna4_async.commit_group()
                cdna4_async.wait_group(NUM_BUFFERS - 1)

            with warp_pipeline_stage("qk_with_kprep"):
                kv_dot = cdna4_async.load_shared_relaxed(
                    kv_smem.index(cur).permute([1, 0]), dot_k_layout)
                acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
                acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)

            with warp_pipeline_stage("v_and_softmax"):
                kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout)
                mask_col = (t * BLOCK + offs_col) < topk
                acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
                acc_s = acc_s * scale
                scores_max_prev = scores_max
                scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
                scores_scale = gl.exp(scores_max_prev - scores_max)
                acc_s = gl.exp(acc_s - scores_max[:, None])
                scores_sum = gl.sum(acc_s, axis=1)
                sum_exp = sum_exp * scores_scale + scores_sum
                acc_s_cast = acc_s.to(gl.bfloat16)

            with warp_pipeline_stage("pv"):
                acc_o *= scores_scale[:, None]
                acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
                acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)

    elif PIPELINE_VARIANT == 2:
        # Variant B: K LDS read is produced in the prefetch stage and carried
        # across one stage boundary before QK consumes it.
        for t in range(num_blocks):
            with warp_pipeline_stage("prefetch_and_kprep"):
                tn = t + NUM_BUFFERS - 1
                v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (tn*BLOCK + v_row)*stride_topk_k,
                                 mask=(tn*BLOCK + v_row) < topk, other=-1)
                cur = t % NUM_BUFFERS
                nxt = tn % NUM_BUFFERS
                v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
                gl.barrier()
                cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets,
                                                  mask=(v_idxs != -1)[:, None])
                cdna4_async.commit_group()
                cdna4_async.wait_group(NUM_BUFFERS - 1)
                kv_dot = cdna4_async.load_shared_relaxed(
                    kv_smem.index(cur).permute([1, 0]), dot_k_layout)

            with warp_pipeline_stage("qk"):
                acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
                acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)

            with warp_pipeline_stage("v_and_softmax"):
                kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout)
                mask_col = (t * BLOCK + offs_col) < topk
                acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
                acc_s = acc_s * scale
                scores_max_prev = scores_max
                scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
                scores_scale = gl.exp(scores_max_prev - scores_max)
                acc_s = gl.exp(acc_s - scores_max[:, None])
                scores_sum = gl.sum(acc_s, axis=1)
                sum_exp = sum_exp * scores_scale + scores_sum
                acc_s_cast = acc_s.to(gl.bfloat16)

            with warp_pipeline_stage("pv"):
                acc_o *= scores_scale[:, None]
                acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
                acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)

    elif PIPELINE_VARIANT == 3:
        # Variant C: early K preparation, then merge QK, V preparation, and
        # softmax so the backend can interleave V reads with the QK tail.
        for t in range(num_blocks):
            with warp_pipeline_stage("prefetch_and_kprep"):
                tn = t + NUM_BUFFERS - 1
                v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (tn*BLOCK + v_row)*stride_topk_k,
                                 mask=(tn*BLOCK + v_row) < topk, other=-1)
                cur = t % NUM_BUFFERS
                nxt = tn % NUM_BUFFERS
                v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
                gl.barrier()
                cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets,
                                                  mask=(v_idxs != -1)[:, None])
                cdna4_async.commit_group()
                cdna4_async.wait_group(NUM_BUFFERS - 1)
                kv_dot = cdna4_async.load_shared_relaxed(
                    kv_smem.index(cur).permute([1, 0]), dot_k_layout)

            with warp_pipeline_stage("qk_v_and_softmax"):
                acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
                acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)
                kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout)
                mask_col = (t * BLOCK + offs_col) < topk
                acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
                acc_s = acc_s * scale
                scores_max_prev = scores_max
                scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
                scores_scale = gl.exp(scores_max_prev - scores_max)
                acc_s = gl.exp(acc_s - scores_max[:, None])
                scores_sum = gl.sum(acc_s, axis=1)
                sum_exp = sum_exp * scores_scale + scores_sum
                acc_s_cast = acc_s.to(gl.bfloat16)

            with warp_pipeline_stage("pv"):
                acc_o *= scores_scale[:, None]
                acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
                acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)

    elif PIPELINE_VARIANT == 4:
        # Variant D: only K preparation is separated; all QK/V/softmax/PV
        # work remains in one stage to maximize normal backend scheduling.
        for t in range(num_blocks):
            with warp_pipeline_stage("prefetch_and_kprep"):
                tn = t + NUM_BUFFERS - 1
                v_idxs = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (tn*BLOCK + v_row)*stride_topk_k,
                                 mask=(tn*BLOCK + v_row) < topk, other=-1)
                cur = t % NUM_BUFFERS
                nxt = tn % NUM_BUFFERS
                v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
                gl.barrier()
                cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets,
                                                  mask=(v_idxs != -1)[:, None])
                cdna4_async.commit_group()
                cdna4_async.wait_group(NUM_BUFFERS - 1)
                kv_dot = cdna4_async.load_shared_relaxed(
                    kv_smem.index(cur).permute([1, 0]), dot_k_layout)

            with warp_pipeline_stage("qk_v_softmax_and_pv"):
                acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
                acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)
                kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout)
                mask_col = (t * BLOCK + offs_col) < topk
                acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
                acc_s = acc_s * scale
                scores_max_prev = scores_max
                scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))
                scores_scale = gl.exp(scores_max_prev - scores_max)
                acc_s = gl.exp(acc_s - scores_max[:, None])
                scores_sum = gl.sum(acc_s, axis=1)
                sum_exp = sum_exp * scores_scale + scores_sum
                acc_s_cast = acc_s.to(gl.bfloat16)
                acc_o *= scores_scale[:, None]
                acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)
                acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)

    else:
        # Static two-slot ping-pong: unroll two sparse tiles per loop body so
        # LDS slot selection is compile-time and no modulo/memdesc select is needed.
        for pair in range(num_blocks // 2):
            t0 = pair * 2
            next0 = t0 + 1
            idx0 = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (next0*BLOCK + v_row)*stride_topk_k,
                           mask=(next0*BLOCK + v_row) < topk, other=-1)
            offsets0 = idx0[:, None]*stride_kvn + v_col[None, :]*stride_kvd
            gl.barrier()
            cdna4_async.buffer_load_to_shared(kv_smem.index(1), kv + by*stride_kvb, offsets0,
                                              mask=(idx0 != -1)[:, None])
            cdna4_async.commit_group()
            cdna4_async.wait_group(1)
            acc_o, sum_exp, scores_max = _consume_attention_tile(
                q_dot, kv_smem.index(0), acc_o, sum_exp, scores_max, offs_col, t0,
                h, topk, scale, BLOCK, dot_k_layout, dot_q_layout, mfma_layout, V_EARLY)

            t1 = t0 + 1
            next1 = t0 + 2
            idx1 = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (next1*BLOCK + v_row)*stride_topk_k,
                           mask=(next1*BLOCK + v_row) < topk, other=-1)
            offsets1 = idx1[:, None]*stride_kvn + v_col[None, :]*stride_kvd
            gl.barrier()
            cdna4_async.buffer_load_to_shared(kv_smem.index(0), kv + by*stride_kvb, offsets1,
                                              mask=(idx1 != -1)[:, None])
            cdna4_async.commit_group()
            cdna4_async.wait_group(1)
            acc_o, sum_exp, scores_max = _consume_attention_tile(
                q_dot, kv_smem.index(1), acc_o, sum_exp, scores_max, offs_col, t1,
                h, topk, scale, BLOCK, dot_k_layout, dot_q_layout, mfma_layout, V_EARLY)

    # ---- Finalize (outside loop after all tiles) ----
    # attn_sink acts like a virtual token that only contributes to the denominator,
    # keeping the softmax stable when very few real tokens are attended to.
    head_idx = gl.arange(0, h, layout=gl.SliceLayout(1, mfma_layout))
    sink = gl.load(attn_sink + head_idx + bz * h)
    sum_exp += gl.exp(sink - scores_max)

    acc_o = acc_o / sum_exp[:, None]  # normalize: divide by the softmax denominator

    # acc_o carries mfma_layout; the store pointers use `blocked`, so convert back.
    acc_o = gl.convert_layout(acc_o, blocked)

    # Write this CTA's [h, d] result to o[by, bx, :, :] -- same layout as q.
    o_ptrs = (o + by*stride_ob + bx*stride_om + global_head_indices[:, None]*stride_oh + dim_indices[None, :]*stride_od)
    gl.store(o_ptrs, acc_o.to(gl.bfloat16))


def _choose_warp_grid(head_block: int, block: int, num_warps: int) -> tuple[int, int]:
    """Factor total waves over useful 16x16 MFMA output tiles.

    Prefer rows first, but never assign more waves to an axis than the QK
    score tile [head_block, block] can use without padding/duplication.
    """
    row_tiles = triton.cdiv(head_block, 16)
    col_tiles = triton.cdiv(block, 16)
    factors = (1, 2, 4, 8)
    candidates = []
    for row_warps in factors:
        if num_warps % row_warps:
            continue
        col_warps = num_warps // row_warps
        if col_warps not in factors:
            continue
        if row_warps <= row_tiles and col_warps <= col_tiles:
            candidates.append((row_warps, col_warps))
    if not candidates:
        raise ValueError(
            f"No useful {num_warps}-wave layout for "
            f"head_block={head_block}, BLOCK={block}"
        )
    return max(candidates, key=lambda x: x[0])


# calls the sparse_attn_kernel gluon kernel
def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor,
    softmax_scale: float, num_buffers: int = 2, head_block: int = 64,
    num_warps: int = 4, swizzle: tuple[int, int, int] = (8, 1, 16),
    pipeline_variant: int = 0, v_early: bool = True,
) -> torch.Tensor:
    b, s, h, d = q.size() #b = batch size, s = sequence length, h = num of attention heads, d=head dimension
    assert head_block % 16 == 0
    assert num_warps in (2, 4, 8)
    row_warps, col_warps = _choose_warp_grid(head_block, 32, num_warps)
    swizzle_vec, swizzle_per_phase, swizzle_max_phase = swizzle
    assert swizzle_vec >= 8
    if pipeline_variant >= 5:
        assert num_buffers == 2
        assert triton.cdiv(topk_idxs.size(2), 32) % 2 == 0
    # Pad to a complete head tile; strip the padding after the kernel.
    padded_h = triton.cdiv(h, head_block) * head_block
    if padded_h != h:
        q = torch.cat([q, q.new_zeros(b, s, padded_h - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(padded_h - h)])
    o = torch.empty_like(q)
    grid = (s, b, padded_h // head_block)

    if softmax_scale is None:
      softmax_scale = (1.0 / d) ** 0.5

    #call to kernel
    sparse_attn_kernel[grid](
          q, kv, o, attn_sink, topk_idxs,
          *q.stride(), *kv.stride(), *o.stride(), *topk_idxs.stride(),
          n=kv.size(1), h=head_block, d=d, topk=topk_idxs.size(2),
          scale=softmax_scale, BLOCK=32, NUM_BUFFERS=num_buffers,
          ROW_WARPS=row_warps, COL_WARPS=col_warps,
          SWIZZLE_VEC=swizzle_vec, SWIZZLE_PER_PHASE=swizzle_per_phase,
          SWIZZLE_MAX_PHASE=swizzle_max_phase,
          PIPELINE_VARIANT=pipeline_variant,
          V_EARLY=v_early,
          num_warps=num_warps,)
    if padded_h != h:
        o = o.narrow(2, 0, h).contiguous()
    return o

# ---------------------------------------------------------------------------
# Numerics tests: compare the Gluon kernel against a pure-PyTorch FP32 reference.
# Run with:  pytest sparse_attn.py
#        or: python sparse_attn.py  (runs pytest)
# ---------------------------------------------------------------------------
import pytest


def _sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Pure-PyTorch FP32 ground truth of the sparse attention algorithm.
    q [b,s,h,d], kv [b,n,d] (shared across heads), attn_sink [h], topk_idxs [b,s,topk]."""
    b, s, h, d = q.shape
    if softmax_scale is None:
        softmax_scale = (1.0 / d) ** 0.5
    q_f, kv_f, sink_f = q.float(), kv.float(), attn_sink.float()
    out = torch.zeros_like(q_f)
    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si].long()                          # [topk]
            kv_g = kv_f[bi, idxs]                                    # [topk, d]
            scores = torch.matmul(q_f[bi, si], kv_g.T) * softmax_scale   # [h, topk]
            scores_max = scores.max(dim=1, keepdim=True).values         # [h, 1]
            exp_scores = torch.exp(scores - scores_max)                 # [h, topk]
            denom = exp_scores.sum(dim=1) + torch.exp(sink_f - scores_max.squeeze(1))
            out[bi, si] = torch.matmul(exp_scores, kv_g) / denom[:, None]
    return out.to(q.dtype)


def _make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices):
    torch.manual_seed(seed)
    q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(b, n, d, dtype=torch.bfloat16, device="cuda")
    attn_sink = (torch.zeros if sink_mode == "zeros" else torch.randn)(
        h, dtype=torch.float32, device="cuda")
    hi = max(1, n // 8) if dup_indices else n   # dup_indices: reuse few distinct rows
    topk_idxs = torch.randint(0, hi, (b, s, topk), dtype=torch.int32, device="cuda")
    return q, kv, attn_sink, topk_idxs


# (name, b, s, h, d, n, topk, kwargs) -- broad shape + edge-case coverage.
_CASES = [
    ("baseline",        dict(b=1, s=128, h=16, d=64,  n=512,  topk=32)),
    # topk vs BLOCK(=64) boundaries
    ("topk=1",          dict(b=1, s=64,  h=16, d=64,  n=512,  topk=1)),
    ("topk=63",         dict(b=1, s=64,  h=16, d=64,  n=512,  topk=63)),
    ("topk=64",         dict(b=1, s=64,  h=16, d=64,  n=512,  topk=64)),
    ("topk=65",         dict(b=1, s=64,  h=16, d=64,  n=512,  topk=65)),
    ("topk=96",         dict(b=1, s=64,  h=16, d=64,  n=512,  topk=96)),
    ("topk=200",        dict(b=1, s=64,  h=16, d=64,  n=512,  topk=200)),
    ("topk=512(=n)",    dict(b=1, s=16,  h=16, d=64,  n=512,  topk=512)),
    # head padding path (h < 16)
    ("h=1",             dict(b=1, s=64,  h=1,  d=64,  n=512,  topk=32)),
    ("h=8",             dict(b=1, s=64,  h=8,  d=64,  n=512,  topk=48)),
    ("h=15",            dict(b=1, s=64,  h=15, d=64,  n=512,  topk=48)),
    # batch / seqlen
    ("b=2",             dict(b=2, s=64,  h=16, d=64,  n=512,  topk=48)),
    ("b=4",             dict(b=4, s=32,  h=16, d=64,  n=512,  topk=48)),
    ("s=1",             dict(b=1, s=1,   h=16, d=64,  n=512,  topk=48)),
    ("s=256",           dict(b=1, s=256, h=16, d=64,  n=512,  topk=48)),
    # head dim
    ("d=32",            dict(b=1, s=64,  h=16, d=32,  n=512,  topk=48)),
    ("d=128",           dict(b=1, s=64,  h=16, d=128, n=512,  topk=48)),
    # KV pool size
    ("n=64",            dict(b=1, s=64,  h=16, d=64,  n=64,   topk=48)),
    ("n=2048",          dict(b=1, s=32,  h=16, d=64,  n=2048, topk=64)),
    # semantic edge cases
    ("sink=zeros",      dict(b=1, s=64,  h=16, d=64,  n=512,  topk=48, sink_mode="zeros")),
    ("dup_indices",     dict(b=1, s=64,  h=16, d=64,  n=512,  topk=64, dup_indices=True)),
    ("custom_scale",    dict(b=1, s=64,  h=16, d=64,  n=512,  topk=48, scale=0.05)),
    # multiple seeds
    ("seed=1",          dict(b=1, s=64,  h=16, d=64,  n=512,  topk=48, seed=1)),
    ("seed=7",          dict(b=1, s=64,  h=16, d=64,  n=512,  topk=48, seed=7)),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("num_buffers", [2, 3, 4], ids=["buf2", "buf3", "buf4"])
@pytest.mark.parametrize("name,cfg", _CASES, ids=[c[0] for c in _CASES])
def test_sparse_attn_numerics(name, cfg, num_buffers):
    b, s, h, d, n, topk = cfg["b"], cfg["s"], cfg["h"], cfg["d"], cfg["n"], cfg["topk"]
    seed = cfg.get("seed", 0)
    sink_mode = cfg.get("sink_mode", "random")
    dup_indices = cfg.get("dup_indices", False)
    scale = cfg.get("scale", None)

    q, kv, attn_sink, topk_idxs = _make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices)
    ref = _sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale=scale)
    out = sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=scale, num_buffers=num_buffers)
    torch.cuda.synchronize()  # ensure kernel is fully complete before comparing

    # NaN/inf appear early when a layout or pipelining bug corrupts the output.
    assert not torch.isnan(out).any(), "output contains NaN"
    assert not torch.isinf(out).any(), "output contains inf"

    # bf16 tolerance: differences of this size are just bf16 rounding vs the fp32 reference.
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
      raise SystemExit(pytest.main([__file__, "-v"]))
      print(out.shape)
