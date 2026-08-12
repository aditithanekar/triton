# Sparse-attention shape dispatch (MI350/gfx950)

Production API: `dsv4_sparse_attn_gluon_kernel_baseline_v1.sparse_attn`.
Unknown shapes use the four-wave single-buffer kernel. The following offline
winners use the four-wave, no-stage double-buffer kernel:

| Shape `(b,s,h,d,n,topk)` | Config | Median vs fallback |
|---|---|---|
| `(1,8000,32,512,8000,512)` | `buffers=2`, `[ROW,COL]=[2,2]`, swizzle `(8,1,32)` | `0.865 ms` vs `1.145 ms` (`-24%`) |
| `(1,8000,64,256,8000,512)` | `buffers=2`, `[ROW,COL]=[4,1]`, swizzle `(16,1,32)` | `0.637 ms` vs `0.726 ms` (`-12%`) |

Both selected configurations are spill-free. Physical HBM bytes remain nearly
constant while achieved bandwidth rises:

| Shape | Fallback HBM | Selected HBM | MFMA note |
|---|---:|---:|---|
| `h=32,d=512` | `1.20 TB/s` | `1.64 TB/s` | selected executes 268.4 GFLOPs instead of the fallback's padded 536.9 GFLOPs |
| `h=64,d=256` | `0.89 TB/s` | `1.04 TB/s` | `MfmaUtil` rises from about `19.3%` to `22.0%` |

Rejected production-shape approaches:

- Dynamic four-wave double buffering: slower than the single-buffer fallback.
- Static two-slot ping-pong: lower registers but still one workgroup/CU and slower.
- `waves_per_eu=2`: reaches two waves/SIMD by spilling 97 VGPRs (272 B scratch/lane).
- Eight-wave `[4,2]` mapping: reaches two waves/SIMD but pays cross-column softmax barriers.
- Warp-pipeline stages A/B/C/D: reduced stages recover a few percent on the
  eight-wave double buffer but do not approach the four-wave single buffer;
  four-wave double staging is neutral or worse.
- Three/four KV buffers: lower per-wave stall but worse occupancy/wall time.

Selection policy is a static exact-shape table; there is no runtime timing or
autotuning. This keeps behavior reproducible and preserves the robust fallback.
