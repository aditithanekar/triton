"""
Profiling script for the Gluon sparse attention kernel.
Warms up (so the Triton JIT compile is NOT profiled), then runs one clean
dispatch for rocprofv3 to capture.

DeepSeek V4 Flash dims:
  h=64 (num_attention_heads), d=512 (head_dim), topk=512 (index_topk)
  s=n=8000 (sequence length / KV cache length, per mentor)
  scale = d ** -0.5

Run under rocprofv3 (5 warmups -> att.json uses kernel_iteration_range [5]):
    rocprofv3 -i att.json \\
              --att-library-path /root/triton/aditi-experiments/test-attention-gpt-oss/opt/rocm/lib \\
              -d att_output \\
              -- python benchmark.py
"""

import torch
from dsv4_sparse_attn_gluon_kernel_baseline_v1 import sparse_attn

# DeepSeek V4 Flash config
b, s, h, d, n, topk = 1, 8000, 64, 512, 8000, 512
scale = d ** -0.5

torch.manual_seed(0)
q         = torch.randn(b, s, h, d,          dtype=torch.bfloat16, device="cuda")
kv        = torch.randn(b, n, d,              dtype=torch.bfloat16, device="cuda")
attn_sink = torch.zeros(h,                    dtype=torch.float32,  device="cuda")
topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32,   device="cuda")

# Warmup -- Triton JIT compiles on first call, don't profile that.
# 5 iterations, so the profiled dispatch is the 6th kernel call
# (att.json: kernel_iteration_range "[5]").
for _ in range(5):
    sparse_attn(q, kv, attn_sink, topk_idxs, scale)
torch.cuda.synchronize()

# This is the dispatch rocprofv3 will capture.
out = sparse_attn(q, kv, attn_sink, topk_idxs, scale)
torch.cuda.synchronize()

print("Output shape:", out.shape)
