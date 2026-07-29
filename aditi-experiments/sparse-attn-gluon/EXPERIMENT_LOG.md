# Sparse-Attn Gluon Optimization — Experiment Log

Kernel: `dsv4_sparse_attn_gluon_kernel_baseline_v1.py` on MI350/gfx950.
Prod shapes: b=1, s=8000, h=64, d=512, topk=512.
Compiler: pip Triton 3.7.1 (the default `import triton`) — keep consistent for all comparisons.
Metrics via `./check.sh <label>` (spill/tests/min-us) + `rocprof-compute` (util/AI/roofline).
Timing note: clocks can't be locked (shared box); use MIN of 100 iters. block32 min is very stable (~0.3% run-to-run).

## Theoretical floors (target)
- Compute floor (100% MFMA BF16): **0.95 ms**
- Memory floor (read gathered KV once, no reuse): **1.09 ms**
- Both ~equal → kernel is fundamentally balanced; endgame ≈ 1ms.

## Results table

| # | change | BLOCK | vgpr | spill | min µs | vs base | MFMA util | VALU util | AI (fl/byte) | HBM GB | bound | tests |
|---|--------|-------|------|-------|--------|---------|-----------|-----------|--------------|--------|-------|-------|
| 0 | baseline | 64 | 512 | 187 | 6666 | 1.00× | ~5%* | — | 29.6 | 18.12 | memory | PASS |
| 1 | BLOCK=32 | 32 | 508 | 0 | 5004 | **1.33×** | 5.52% | 32.25% | 235 | 2.28 | compute | PASS |
| 2 | V direct global-load into dot_k | 32 | 512 | 172 | 11307 | **0.44× (WORSE)** | n/m | n/m | n/m | n/m | — | PASS |

\* baseline util not separately profiled; ~5% inferred. n/m = not measured (change reverted/abandoned).

## What we learned per experiment

### #1 BLOCK=64 → BLOCK=32  ✅ KEPT (current baseline)
- Mentor's suggestion: shrink block before LDS work.
- **Killed ALL register spills (187→0)**, 25% faster (6666→5004µs).
- WHY: register pressure = peak simultaneous liveness vs 256-VGPR ceiling. BLOCK-dependent tensors (kv_global/kv_dot/kv_v_dot/acc_s) halved → combined peak dropped from ~272 to ~168 regs/thread → under 256 → no spill. Rescued the BLOCK-INDEPENDENT Q spill too (collateral spills vanish once aggregate is under the line).
- SIDE EFFECT: flipped bottleneck. Was memory-bound (AI 29.6); spill was ~87% of HBM traffic. Removing it → AI jumped to 235, now COMPUTE-bound. HBM 18.12→2.28GB (writes 7.64→0.52GB == exact output size, proving the rest was spill). L2 hit 46.7→73.2%.
- NEW BOTTLENECK (measured): MFMA util only 5.52%, VALU 32.25% (6× MFMA). Matrix cores idle 94.5%. ISA: 512 v_perm + 504 v_accvgpr (VGPR↔AGPR marshal) + 192 ds vs only 10 v_exp → VALU is ~99% layout-CONVERT overhead, ~1% real softmax. Occupancy 98.7% (not the problem), branches 2.46% (not the problem), VMEM 1.9% (not memory-bound).
- => Next lever = eliminate convert_layout.

### #2 V loaded directly into dot_k via a 2nd global load  ❌ REVERTED
- Idea: skip the `kv_v_dot = convert_layout(kv_global, dot_k)` by loading a separate KV copy already in dot_k layout (gl.load CAN target dot_k directly — verified). Extra global load assumed ~free since compute-bound w/ 90% spare BW.
- RESULT: correct (tests PASS) but **2.3× SLOWER (5004→11307µs), spill returned 0→172**.
- WHY IT FAILED: two full [BLOCK,d] KV tensors now live in registers simultaneously (kv_global for K^T + kv_v for V) → back over the 256 ceiling → spill returned. The "extra load is cheap" reasoning was right about BANDWIDTH but ignored register LIVENESS — a second copy is a second live tensor.
- LESSON: this is the GEMM-tutorial "clean fix regresses two layers down." Justifies LDS: staging KV in shared memory means only ONE operand form is materialized in registers at a time (K^T used early then dead; V read late) → no double-copy → no spill. This failure is the evidence that LDS (not global-reload) is the correct convert-elimination mechanism.

## Current plan (evolving, not rewriting)
Evolve toward: KV staged in LDS once per tile, BOTH K^T and V read from LDS into their dot layouts (zero KV register copies, both KV converts gone). Two measured steps:
- **Step 1 (next):** stage KV→LDS, read V from LDS into dot_k (replaces the failed #2 global kv_v). Leave K^T on kv_global registers (safety net). Verify: V perms drop, spill stays low, LDS-read-is-free hypothesis confirmed.
- **Step 2:** read K^T from same LDS buffer, delete kv_global register load. Zero KV register copies, both converts gone.
Then: P convert (transpose-chain or accept), stage Q→LDS, pipeline, sparsity.

## Open questions
- Is LDS→dot_k read actually FREE (no perms)? Couldn't prove in isolated probe (DCE). Step 1 answers it on the real kernel.
- LDS load constraint (verified): source blocked layout for global_load_to_shared MUST be threadsPerWarp=[1,64], sizePerThread=[1,8] on gfx950.
