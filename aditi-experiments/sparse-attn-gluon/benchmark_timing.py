"""
Wall-clock timing harness for the Gluon sparse attention kernel.

Separate from benchmark.py (which is for rocprofv3 ATT capture) -- do NOT profile
and time in the same run, profiling perturbs timing.

Before running, lock the GPU clocks so run-to-run jitter doesn't swamp deltas:
    rocm-smi --setperflevel high
    rocm-smi --showclocks   # confirm it took

Then:
    python benchmark_timing.py

DeepSeek V4 Flash dims:
  h=64 (num_attention_heads), d=512 (head_dim), topk=512 (index_topk)
  s=n=8000 (sequence length / KV cache length)
  scale = d ** -0.5
"""

import statistics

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

# Warmup -- Triton JIT compiles on first call, plus lets the caches/clocks settle.
for _ in range(10):
    sparse_attn(q, kv, attn_sink, topk_idxs, scale)
torch.cuda.synchronize()

# Timed loop. CUDA events time on the GPU stream (excludes Python/launch overhead),
# the ROCm equivalent of cudaEventRecord. Per-iteration events so we can see variance,
# not just the average.
iters = 100
start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
end   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

for i in range(iters):
    start[i].record()
    out = sparse_attn(q, kv, attn_sink, topk_idxs, scale)
    end[i].record()
torch.cuda.synchronize()

times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(start, end)]  # ms -> us

print(f"iters   {iters}")
print(f"min     {min(times_us):.2f} us   <- headline (cleanest signal)")
print(f"median  {statistics.median(times_us):.2f} us")
print(f"mean    {statistics.mean(times_us):.2f} us")
print(f"max     {max(times_us):.2f} us")
print(f"stdev   {statistics.stdev(times_us):.2f} us")
