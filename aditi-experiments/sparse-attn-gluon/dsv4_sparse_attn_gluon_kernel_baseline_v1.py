"""
This file implements a CDNA4 (gfx950) Sparse multi-head Attention kernel.
Based on DeepSeekv4-Flash's TileLang implementation: 
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py#L277-L368 


It includes the Gluon kernel and (will need to add tests/benchmarking (later)).
"""

import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
# from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage
# from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async

@gluon.jit
def sparse_attn_kernel(
    q, kv, o, attn_sink, topk_idxs,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_kvb, stride_kvn, stride_kvd,
    stride_ob, stride_om, stride_oh, stride_od,
    stride_topk_b, stride_topk_m, stride_topk_k,
    n: gl.constexpr,
    h: gl.constexpr,
    d: gl.constexpr,
    topk: gl.constexpr,
    scale: gl.constexpr,
    BLOCK: gl.constexpr,):
    
    bx = gl.program_id(0)  # query position
    by = gl.program_id(1)  # batch

    num_stages = 2
    threads = 256
    num_blocks = tl.cdiv(topk, BLOCK)

    #initialize tensors
    accumulate_output = gl.zeros(shape=[h,d], dtype=gl.float32, layout =None)
    sum_exp = gl.zeros(shape=[h], dtype=gl.float32, layout=None)
    scores_max = gl.full(shape=[h], value=float('-inf'), dtype=gl.float32)
    #later change to be gl.allocate_shared_memory(gl.float32, shape=, layout=) and async_load refer to this: https://triton-lang.org/main/getting-started/tutorials/gluon/async-copy.html
    # later can use warp_pipeline_stage to have pipelining. but for now ignore num_stages
    
    head_indices = gl.arange(0, h, layout=None)   # [0, 1, ..., h-1]
    dim_indices = gl.arange(0, d, layout=None)   # [0, 1, ..., d-1]

    q_ptrs = (q + by*stride_qb + bx * stride_qm + head_indices[:, None]*stride_qh + dim_indices[None, :]*stride_qd)
    q_block = tl.load(q_ptrs) 

    offs_block = gl.arange(0, BLOCK, layout=None) # (this is i )use this is you are loading multiple elems across this dimension
    for t in range(num_blocks):
        mask_idxs = t * BLOCK + offs_block < topk  
        idxs = gl.load(topk_idxs + by * stride_topk_b + bx * stride_topk_m + stride_topk_k * (t * BLOCK * offs_block), mask=mask_idxs, other=-1)

        mask_kv_idx = idxs != -1
        kv_global = gl.load(kv + by*stride_kvb + idxs[:, None]*stride_kvn + dim_indices[None,:]*stride_kvd, mask=mask_kv_idx[:, None], other=0.0)
        
        acc_s = tl.where(idxs[None, :]!=-1, 0.0, float('-inf') )
        acc_s = gl.dot_fma(q_block, tl.trans(kv_global), acc=acc_s)
        

        





# calls the sparse_attn_kernel gluon kernel
def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    b, s, h, d = q.size() #b = batch size, s = sequence length, h = num of attention heads,d=head dimension
    # Pad heads to 16 for kernel efficiency (stripped after)
    if h < 16:
        q = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    o = torch.empty_like(q)
    H = q.size(2)
    grid = (s, b)
    if softmax_scale is None:
      softmax_scale = (1.0 / d) ** 0.5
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
    

