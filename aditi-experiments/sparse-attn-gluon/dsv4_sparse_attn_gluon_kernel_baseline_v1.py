"""
This file implements a CDNA4 (gfx950) Sparse multi-head Attention kernel.
Based on DeepSeekv4-Flash's TileLang implementation:
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py#L277-L368

What "sparse" means here: rather than every query attending to all `n` KV
tokens, each query attends to only `topk` of them. Those positions are chosen
upstream and handed in as `topk_idxs`; the kernel gathers just those rows and
runs a standard FlashAttention-style online softmax over the small gathered set.

Status: correctness-first baseline (very unoptimized! to be optimized soon in next pass!) 

It uses `dot_fma` (plain FMA units) instead
of the MFMA matrix cores, and has no use of LDS, async loading, or pipelining yet. 

Validated against a PyTorch reference and the TileLang kernel.
"""

import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
# from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage  # use these imports later! 
# from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async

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
    # Strides are constexpr: they're derived from the (fixed) shapes, so making
    # them compile-time constants lets the compiler constant-fold the pointer
    # arithmetic instead of doing runtime multiplies in every load/store.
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
    num_blocks = tl.cdiv(topk, BLOCK)  # number of KV tiles to loop over

    # ---- minimum layouts required for a Gluon dot (dot_fma) ----
    # 1 BlockedLayout parent + 1 DotOperandLayout per operand; acc uses the BlockedLayout.
    blocked: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [gl.num_warps(), 1], [1, 0])
    dot_q_layout: gl.constexpr = gl.DotOperandLayout(parent=blocked, operand_index=0, k_width=0)
    dot_k_layout: gl.constexpr = gl.DotOperandLayout(parent=blocked, operand_index=1, k_width=0)

    # Running online-softmax state, carried across KV tiles:
    # The [h] vectors use SliceLayout(1, blocked) so they line up with reductions of [h, BLOCK] score tile along its columns (axis 1).
    acc_o = gl.zeros(shape=[h,d], dtype=gl.float32, layout =blocked)
    sum_exp = gl.zeros(shape=[h], dtype=gl.float32, layout=gl.SliceLayout(1, blocked))
    scores_max = gl.full(shape=[h], value=float('-inf'), dtype=gl.float32, layout=gl.SliceLayout(1, blocked))
    
    # **todo for me later change to be gl.allocate_shared_memory(gl.float32, shape=, layout=) and async_load refer to this: https://triton-lang.org/main/getting-started/tutorials/gluon/async-copy.html
    # **later can use warp_pipeline_stage to have pipelining. but for now ignore num_stages


    # Index vectors for addressing a 2D tile
    head_indices = gl.arange(0, h, layout=gl.SliceLayout(1, blocked))   # [0, 1, ..., h-1]
    dim_indices = gl.arange(0, d, layout=gl.SliceLayout(0, blocked))   # [0, 1, ..., d-1]

    # Load this CTA's query tile [h, d] once (batch by, query position bx, all heads, all dims), then reuse it for every KV tile in the loop below.
    q_ptrs = (q + by*stride_qb + bx * stride_qm + head_indices[:, None]*stride_qh + dim_indices[None, :]*stride_qd)
    q_block = gl.load(q_ptrs)
    q_dot = gl.convert_layout(q_block, dot_q_layout)  # reshuffle into the dot's operand-0 layout

    # idxs is used in two orientations: as rows of the kv tile [BLOCK, d] and as
    # columns of acc_s [h, BLOCK]. offs_row indexes the kv rows (dim 0 of that tile).
    offs_row = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, blocked)) # (this is i) rows of kv tile
    offs_col = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, blocked)) # cols of acc_s tile

    # Loop over the topk KV rows, BLOCK at a time (one tile per iteration).
    for t in range(num_blocks):
        # ---- Gather this tile's KV rows (scattered load; -1 rows masked to 0) ----
        mask_row = (t * BLOCK + offs_row) < topk
        idxs = gl.load(topk_idxs + by * stride_topk_b + bx * stride_topk_m + (t * BLOCK + offs_row) * stride_topk_k, mask=mask_row, other=-1)

        mask_kv_idx = idxs != -1
        kv_global = gl.load(kv + by*stride_kvb + idxs[:, None]*stride_kvn + dim_indices[None,:]*stride_kvd, mask=mask_kv_idx[:, None], other=0.0)
        kv_dot = gl.convert_layout(gl.permute(kv_global, [1, 0]), dot_k_layout)  # [BLOCK,d] -> K^T [d,BLOCK]

        # ---- Scores: acc_s = (q @ K^T) * scale ----
        acc_s = gl.zeros([h, BLOCK], gl.float32, blocked)
        acc_s = gl.dot_fma(q_dot, kv_dot, acc=acc_s)

        mask_col = (t * BLOCK + offs_col) < topk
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
        kv_v_dot  = gl.convert_layout(kv_global, dot_k_layout)     # operand_index=1, NO transpose
        acc_o = gl.dot_fma(acc_s_dot, kv_v_dot, acc=acc_o)   #GEMM
    
    # ---- Finalize (outside loop after all tiles) ----
    # attn_sink acts like a virtual token that only contributes to the denominator,
    # keeping the softmax stable when very few real tokens are attended to.
    head_idx = gl.arange(0, h, layout=gl.SliceLayout(1, blocked))
    sink = gl.load(attn_sink + head_idx)
    sum_exp += gl.exp(sink - scores_max)

    acc_o = acc_o / sum_exp[:, None]  # normalize: divide by the softmax denominator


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
          scale=softmax_scale, BLOCK=64,)
    if h < 16:
        o = o.narrow(2, 0, h).contiguous()
    return o

if __name__ == "__main__":
      b, s, h, d, n, topk = 1, 128, 16, 64, 512, 32
      q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device='cuda')
      kv = torch.randn(b, n, d, dtype=torch.bfloat16, device='cuda')
      attn_sink = torch.zeros(h, dtype=torch.float32, device='cuda')
      topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32, device='cuda')
      out = sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=None)
      print(out.shape)
    

