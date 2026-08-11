"""
This file implements a CDNA4 (gfx950) Sparse multi-head Attention kernel.
Based on DeepSeekv4-Flash's TileLang implementation:
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py#L277-L368

What "sparse" means here: rather than every query attending to all `n` KV
tokens, each query attends to only `topk` of them. Those positions are chosen
upstream and handed in as `topk_idxs`; the kernel gathers just those rows and
runs a standard FlashAttention-style online softmax over the small gathered set.

Status: correctness-first baseline (still to be optimized in the next pass!)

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
# from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage  # use these imports later!
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async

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
    ):

    bx = gl.program_id(0)  # query position
    by = gl.program_id(1)  # batch

    # num_stages = 2 # not needed yet (pipelining)
    num_blocks = tl.cdiv(topk, BLOCK)  # number of KV tiles to loop over (dynamic; keeps main loop rolled)
    # constexpr copy so it can size the hoisted-index LDS buffer + drive the static fill loop.
    num_blocks_c: gl.constexpr = (topk + BLOCK - 1) // BLOCK

    # ---- layouts ----
    # `blocked` is used for plain global loads (q, kv, indices).
    # `mfma_layout` is the AMD matrix-core layout (gfx950 == version 4); the dots run on the MFMA units and their accumulators carry this layout.
    # DotOperandLayout parents point at mfma_layout, with k_width=8 for bf16.
    blocked: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [gl.num_warps(), 1], [1, 0])
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32],
                                                     transposed=True, warps_per_cta=[gl.num_warps(), 1])
    dot_q_layout: gl.constexpr = gl.DotOperandLayout(parent=mfma_layout, operand_index=0, k_width=8)
    dot_k_layout: gl.constexpr = gl.DotOperandLayout(parent=mfma_layout, operand_index=1, k_width=8)

    # Layouts for LDS staging of V.
    # kv_smem_layout: how KV sits in LDS. Swizzled to avoid bank conflicts on the MFMA
    # dot-operand reads; vec MUST be >= k_width(8) or the operand is silently corrupted
    # (wrong numbers, not a compile error). (vec=8, per_phase=1, max_phase=32) was the
    # sweep winner at d=512 -- cut bank conflicts and ~36% off wall-clock vs trivial (1,1,1).
    # kv_load_blocked: the blocked layout for the global->LDS load. Each thread must load a
    # 128-bit (8x bf16) contiguous chunk and the lanes must exactly cover d, so
    # threadsPerWarp = [64/(d/8), d/8]; otherwise direct-to-LDS fails to lower.
    kv_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 32, [1, 0])
    kv_load_blocked: gl.constexpr = gl.BlockedLayout([1, 8], [64 // (d // 8), d // 8], [gl.num_warps(), 1], [1, 0])

    # Running online-softmax state, carried across KV tiles:
    # The [h] vectors use SliceLayout(1, mfma_layout) so they line up with reductions
    # of the [h, BLOCK] score tile (which now carries mfma_layout) along its columns.
    acc_o = gl.zeros(shape=[h,d], dtype=gl.float32, layout=mfma_layout)
    sum_exp = gl.zeros(shape=[h], dtype=gl.float32, layout=gl.SliceLayout(1, mfma_layout))
    scores_max = gl.full(shape=[h], value=float('-inf'), dtype=gl.float32, layout=gl.SliceLayout(1, mfma_layout))

    # **later can use warp_pipeline_stage to have pipelining. but for now ignore num_stages

    # Index vectors for addressing a 2D tile
    head_indices = gl.arange(0, h, layout=gl.SliceLayout(1, blocked))   # [0, 1, ..., h-1]
    dim_indices = gl.arange(0, d, layout=gl.SliceLayout(0, blocked))   # [0, 1, ..., d-1]

    # Load this CTA's query tile [h, d] once (batch by, query position bx, all heads, all dims), then reuse it for every KV tile in the loop below.
    q_ptrs = (q + by*stride_qb + bx * stride_qm + head_indices[:, None]*stride_qh + dim_indices[None, :]*stride_qd)
    q_block = gl.load(q_ptrs)
    q_dot = gl.convert_layout(q_block, dot_q_layout)  # reshuffle into the dot's operand-0 layout

    # idxs is used as columns of acc_s [h, BLOCK]. offs_row indexes the kv rows (dim 0 of that tile).
    offs_col = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, mfma_layout)) # cols of acc_s tile (mfma)

    # ---- Double-buffered KV LDS pool ----
    # Two [BLOCK, d] slots so the NEXT tile's async load streams into one slot while
    # the matmuls consume the OTHER. Buffer t lives in slot (t % 2). Zeroed once up
    # front because buffer_load_to_shared leaves masked lanes untouched (stale/uninit).
    NUM_BUFFERS: gl.constexpr = 2
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_BUFFERS, BLOCK, d], kv_smem_layout)
    for b in gl.static_range(NUM_BUFFERS):
        kv_smem.index(b).store(gl.zeros([BLOCK, d], gl.bfloat16, kv_load_blocked))
    gl.barrier()

    v_row = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, kv_load_blocked))
    v_col = gl.arange(0, d,     layout=gl.SliceLayout(0, kv_load_blocked))

    # ---- HOIST ALL INDICES: gather every tile's [BLOCK] index row from HBM ONCE, up front,
    # and stage them in LDS. The main loop then reads each tile's row from LDS (fast, on-chip)
    # instead of doing a global index load every iteration -> tight loop, no in-loop HBM index.
    # idx_row_layout is 1-D (the [BLOCK] row). The buffer is [num_blocks_c, BLOCK]; .index(t)
    # reduces to a [BLOCK] row whose 1-D layout stays rank-consistent (Gluon requires the shared
    # layout rank == shape_ndims or shape_ndims-1). Filled row-by-row (a bulk 2-D store into a
    # rank-1 layout is rejected), mirroring the kv_smem.index(b).store pattern above.
    idx_row_layout: gl.constexpr = gl.SliceLayout(1, kv_load_blocked)
    idx_smem = gl.allocate_shared_memory(gl.int32, [num_blocks_c, BLOCK],
                                         gl.SwizzledSharedLayout(1, 1, 1, [0]))
    # Software-pipeline the prologue: hold the load for row `it` in a scalar var, issue the
    # NEXT row's load, THEN store the current one. So each store overlaps the next load's
    # ~700cyc latency instead of waiting on its own load (de-serializes the load->store chain
    # the trace showed stalling). Uses only a scalar carry (no container -> Gluon-legal).
    # No other=-1 sentinel: past-topk index slots in LDS may hold garbage, but every CONSUMER
    # below masks by position ((t*BLOCK+v_row) < topk), so garbage slots are never gathered.
    it_row = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + (0*BLOCK + v_row)*stride_topk_k,
                     mask=(0*BLOCK + v_row) < topk)
    for it in gl.static_range(num_blocks_c):
        if it + 1 < num_blocks_c:
            nxt_row = gl.load(topk_idxs + by*stride_topk_b + bx*stride_topk_m + ((it+1)*BLOCK + v_row)*stride_topk_k,
                              mask=((it+1)*BLOCK + v_row) < topk)
        idx_smem.index(it).store(it_row)
        if it + 1 < num_blocks_c:
            it_row = nxt_row
    gl.barrier()

    # ---- Prologue: prefetch tile 0 so the pipeline starts with one load in flight ----
    row_valid0 = (0*BLOCK + v_row) < topk   # positional mask replaces the -1 sentinel test
    v_idxs = idx_smem.index(0).load(layout=idx_row_layout)
    v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd
    cdna4_async.buffer_load_to_shared(kv_smem.index(0), kv + by*stride_kvb, v_offsets, mask=row_valid0[:, None])
    cdna4_async.commit_group()

    # Loop over the topk KV rows, BLOCK at a time (one tile per iteration).
    for t in range(num_blocks):
        tn = t + 1
        cur = t % NUM_BUFFERS       # slot holding tile t (already in flight from prev iter / prologue)
        nxt = (t + 1) % NUM_BUFFERS # slot we prefetch tile t+1 into
        # tile t+1's indices: read the pre-staged row from LDS (no global load in the loop).
        # For the last iteration tn == num_blocks is out of range; clamp the slot and mask the
        # past-end rows to -1 so the masked KV prefetch writes nothing (same as before).
        tn_safe = min(tn, num_blocks_c - 1)
        # positional mask handles BOTH per-tile validity AND the last-iter overrun (tn past end):
        # rows where tn*BLOCK+v_row >= topk are masked out of the KV gather, so the clamped-slot
        # read + any garbage in it never contributes. Replaces the gl.where(-1) + (v_idxs!=-1).
        row_valid = (tn*BLOCK + v_row) < topk
        v_idxs = idx_smem.index(tn_safe).load(layout=idx_row_layout)
        v_offsets = v_idxs[:, None]*stride_kvn + v_col[None, :]*stride_kvd

        # ---- Prefetch tile t+1 into the OTHER slot BEFORE we wait on / consume tile t.
        # This is what creates the overlap: this load streams during tile t's matmuls.
        # The barrier guards the WAR hazard -- slot `nxt` was consumed by tile (t-1)'s
        # reads below, so we must not overwrite it until those reads have all retired.
        # For t = num_blocks-1, t+1 is past the end: every row masks out, so this is a
        # real load that writes nothing -- keeping exactly 2 groups outstanding so the
        # single wait_group(1) below is always correct (no last-iteration special case).
        gl.barrier()

        cdna4_async.buffer_load_to_shared(kv_smem.index(nxt), kv + by*stride_kvb, v_offsets, mask=row_valid[:, None])
        cdna4_async.commit_group()

        # ---- Wait for tile t only (the OLDER of the 2 in-flight groups); the tile-(t+1)
        # prefetch keeps flying. This replaces the old wait_group(0) full drain. ----
        cdna4_async.wait_group(1)
        # Relaxed shared loads: wait_group(1) already guarantees tile t landed in LDS,
        # so tell the compiler NOT to emit a redundant vmcnt(0) drain before the ds_read
        # (which would also wait on the still-in-flight tile-(t+1) prefetch, killing overlap).
        kv_dot = cdna4_async.load_shared_relaxed(kv_smem.index(cur).permute([1, 0]), dot_k_layout)

        # ---- Scores: acc_s = (q @ K^T) * scale ----
        acc_s = gl.zeros([h, BLOCK], gl.float32, mfma_layout)
        acc_s = gl.amd.cdna4.mfma(q_dot, kv_dot, acc_s)

        mask_col = (t * BLOCK + offs_col) < topk

        kv_v = cdna4_async.load_shared_relaxed(kv_smem.index(cur), dot_k_layout) # not needed until the 2nd mfma

        
        acc_s = gl.where(mask_col[None, :], acc_s, float('-inf'))
        acc_s = acc_s * scale

        # ---- Online softmax update ----
        # when the running max grows, prior sum_exp/acc_o are too big by
        # scores_scale = exp(old_max - new_max), so we rescale them below
        scores_max_prev = scores_max
        scores_max = gl.maximum(scores_max, gl.max(acc_s, axis=1))  # now update
        scores_scale = gl.exp(scores_max_prev - scores_max)

        acc_s = gl.exp(acc_s - scores_max[:, None])  # softmax numerators (max subtracted for stability)
        scores_sum = gl.sum(acc_s, axis=1)
        sum_exp = sum_exp * scores_scale + scores_sum  # rescale old denom, add this tile
        acc_s_cast = acc_s.to(gl.bfloat16)  # dot inputs are BF16

        # ---- Accumulate output: acc_o = acc_o*scores_scale + P @ V ----
        acc_o *= scores_scale[:, None]

        acc_s_dot = gl.convert_layout(acc_s_cast, dot_q_layout)   # operand_index=0
        acc_o = gl.amd.cdna4.mfma(acc_s_dot, kv_v, acc_o)   # P @ V on matrix cores

    # ---- Finalize (outside loop after all tiles) ----
    # attn_sink acts like a virtual token that only contributes to the denominator,
    # keeping the softmax stable when very few real tokens are attended to.
    head_idx = gl.arange(0, h, layout=gl.SliceLayout(1, mfma_layout))
    sink = gl.load(attn_sink + head_idx)
    sum_exp += gl.exp(sink - scores_max)

    acc_o = acc_o / sum_exp[:, None]  # normalize: divide by the softmax denominator

    # acc_o carries mfma_layout; the store pointers use `blocked`, so convert back.
    acc_o = gl.convert_layout(acc_o, blocked)

    # Write this CTA's [h, d] result to o[by, bx, :, :] -- same layout as q.
    o_ptrs = (o + by*stride_ob + bx*stride_om + head_indices[:, None]*stride_oh + dim_indices[None, :]*stride_od)
    gl.store(o_ptrs, acc_o.to(gl.bfloat16))


# calls the sparse_attn_kernel gluon kernel
def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    b, s, h, d = q.size() #b = batch size, s = sequence length, h = num of attention heads, d=head dimension
    # Pad heads to 16 for kernel efficiency (stripped after)
    if h < 16:
        q = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    o = torch.empty_like(q)
    H = q.size(2)
    grid = (s, b)

    if softmax_scale is None:
      softmax_scale = (1.0 / d) ** 0.5

    #call to kernel
    sparse_attn_kernel[grid](
          q, kv, o, attn_sink, topk_idxs,
          *q.stride(), *kv.stride(), *o.stride(), *topk_idxs.stride(),
          n=kv.size(1), h=H, d=d, topk=topk_idxs.size(2),
          scale=softmax_scale, BLOCK=32,)
    if h < 16:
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
@pytest.mark.parametrize("name,cfg", _CASES, ids=[c[0] for c in _CASES])
def test_sparse_attn_numerics(name, cfg):
    b, s, h, d, n, topk = cfg["b"], cfg["s"], cfg["h"], cfg["d"], cfg["n"], cfg["topk"]
    seed = cfg.get("seed", 0)
    sink_mode = cfg.get("sink_mode", "random")
    dup_indices = cfg.get("dup_indices", False)
    scale = cfg.get("scale", None)

    q, kv, attn_sink, topk_idxs = _make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices)
    ref = _sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale=scale)
    out = sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=scale)
    torch.cuda.synchronize()  # ensure kernel is fully complete before comparing

    # NaN/inf appear early when a layout or pipelining bug corrupts the output.
    assert not torch.isnan(out).any(), "output contains NaN"
    assert not torch.isinf(out).any(), "output contains inf"

    # bf16 tolerance: differences of this size are just bf16 rounding vs the fp32 reference.
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
      raise SystemExit(pytest.main([__file__, "-v"]))
      print(out.shape)
