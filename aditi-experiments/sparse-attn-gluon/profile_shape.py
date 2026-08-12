"""Minimal warmed Gluon dispatch used by rocprof-compute shape sweeps."""

import os

import torch

from dsv4_sparse_attn_gluon_kernel_baseline_v1 import sparse_attn as production_sparse_attn


b = int(os.environ.get("B", 1))
s = int(os.environ.get("S", 8000))
h = int(os.environ.get("H", 64))
d = int(os.environ.get("D", 512))
n = int(os.environ.get("N", 8000))
topk = int(os.environ.get("TOPK", 512))

torch.manual_seed(0)
q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device="cuda")
kv = torch.randn(b, n, d, dtype=torch.bfloat16, device="cuda")
attn_sink = torch.zeros(h, dtype=torch.float32, device="cuda")
topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32, device="cuda")

variant = os.environ.get("KERNEL_VARIANT", "production")
if variant == "production":
    run = lambda: production_sparse_attn(q, kv, attn_sink, topk_idxs, d**-0.5)
else:
    from dsv4_ktpipe import sparse_attn as experimental_sparse_attn

    num_buffers = int(os.environ.get("NUM_BUFFERS", 1))
    num_warps = int(os.environ.get("NUM_WARPS", 8))
    pipeline_variant = int(os.environ.get("PIPELINE_VARIANT", 0))
    swizzle = tuple(int(x) for x in os.environ.get("SWIZZLE", "8,1,16").split(","))
    run = lambda: experimental_sparse_attn(
        q,
        kv,
        attn_sink,
        topk_idxs,
        d**-0.5,
        num_buffers=num_buffers,
        head_block=h,
        num_warps=num_warps,
        swizzle=swizzle,
        pipeline_variant=pipeline_variant,
    )

for _ in range(6):
    run()
torch.cuda.synchronize()
