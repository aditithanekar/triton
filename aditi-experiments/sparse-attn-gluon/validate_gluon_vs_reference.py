"""
Validation: compare the Gluon sparse_attn kernel against a pure-PyTorch reference
implementation of the same algorithm (DeepSeek-V4-Flash sparse attention).

This imports sparse_attn from the baseline file WITHOUT modifying it.

Coverage:
  - many shapes (b, s, h, d, n, topk)
  - topk not a multiple of BLOCK (partial last tile)
  - topk smaller than / equal to / larger than BLOCK
  - head padding path (h < 16)
  - duplicate + repeated indices, out-of-loop sink correction
  - zero vs random attn_sink, default vs custom softmax_scale
  - multiple seeds
Each case is isolated in try/except so a compile/layout/numerical failure in one
case does not abort the rest; a summary table is printed at the end.
"""

import torch

from dsv4_sparse_attn_gluon_kernel_baseline_v1 import sparse_attn


def sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Pure-PyTorch ground-truth (FP32 math) of the sparse attention kernel.

    q:          [b, s, h, d]
    kv:         [b, n, d]      (shared across heads, MLA-style)
    attn_sink:  [h]            (per-head learnable denominator bias)
    topk_idxs:  [b, s, topk]   (int indices into kv's n dim)
    """
    b, s, h, d = q.shape
    if softmax_scale is None:
        softmax_scale = (1.0 / d) ** 0.5

    q_f = q.float()
    kv_f = kv.float()
    sink_f = attn_sink.float()
    out = torch.zeros_like(q_f)

    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si].long()          # [topk]
            kv_g = kv_f[bi, idxs]                     # [topk, d]
            q_heads = q_f[bi, si]                     # [h, d]

            scores = torch.matmul(q_heads, kv_g.T) * softmax_scale  # [h, topk]

            scores_max = scores.max(dim=1, keepdim=True).values     # [h, 1]
            exp_scores = torch.exp(scores - scores_max)             # [h, topk]
            sink_contrib = torch.exp(sink_f - scores_max.squeeze(1))  # [h]
            denom = exp_scores.sum(dim=1) + sink_contrib            # [h]

            out[bi, si] = torch.matmul(exp_scores, kv_g) / denom[:, None]  # [h, d]

    return out.to(q.dtype)


def make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices):
    torch.manual_seed(seed)
    q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(b, n, d, dtype=torch.bfloat16, device="cuda")

    if sink_mode == "zeros":
        attn_sink = torch.zeros(h, dtype=torch.float32, device="cuda")
    else:
        attn_sink = torch.randn(h, dtype=torch.float32, device="cuda")

    if dup_indices:
        # force heavy duplication: only a few distinct indices repeated
        distinct = max(1, n // 8)
        topk_idxs = torch.randint(0, distinct, (b, s, topk), dtype=torch.int32, device="cuda")
    else:
        topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32, device="cuda")

    return q, kv, attn_sink, topk_idxs


def run_case(name, b, s, h, d, n, topk, seed=0, sink_mode="random",
             scale=None, dup_indices=False, atol=1e-2, rtol=1e-2):
    try:
        q, kv, attn_sink, topk_idxs = make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices)

        ref = sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale=scale)
        out = sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=scale)

        if out.shape != ref.shape:
            return (name, "SHAPE-MISMATCH", f"{tuple(out.shape)} vs {tuple(ref.shape)}")

        max_abs = (out.float() - ref.float()).abs().max().item()
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
        return (name, "PASS", f"max_abs={max_abs:.2e}")
    except AssertionError as e:
        # numerical mismatch — surface the max diff + a compact reason
        first_line = str(e).strip().splitlines()[0] if str(e).strip() else "assert_close failed"
        try:
            max_abs = (out.float() - ref.float()).abs().max().item()
            return (name, "NUM-FAIL", f"max_abs={max_abs:.2e} | {first_line}")
        except Exception:
            return (name, "NUM-FAIL", first_line)
    except Exception as e:
        # compile/layout/runtime error
        return (name, "ERROR", f"{type(e).__name__}: {str(e).splitlines()[0][:120]}")


CASES = [
    # ---- baseline sanity ----
    dict(name="baseline",            b=1, s=128, h=16, d=64, n=512, topk=32),

    # ---- topk vs BLOCK(=64) boundary behavior ----
    dict(name="topk=1",             b=1, s=64,  h=16, d=64, n=512, topk=1),
    dict(name="topk=16",            b=1, s=64,  h=16, d=64, n=512, topk=16),
    dict(name="topk=63(1 short)",   b=1, s=64,  h=16, d=64, n=512, topk=63),
    dict(name="topk=64(=BLOCK)",    b=1, s=64,  h=16, d=64, n=512, topk=64),
    dict(name="topk=65(1 over)",    b=1, s=64,  h=16, d=64, n=512, topk=65),
    dict(name="topk=96(1.5 blk)",   b=1, s=64,  h=16, d=64, n=512, topk=96),
    dict(name="topk=128(2 blk)",    b=1, s=64,  h=16, d=64, n=512, topk=128),
    dict(name="topk=200(odd)",      b=1, s=64,  h=16, d=64, n=512, topk=200),
    dict(name="topk=256(4 blk)",    b=1, s=32,  h=16, d=64, n=512, topk=256),
    dict(name="topk=512(=n)",       b=1, s=16,  h=16, d=64, n=512, topk=512),

    # ---- head padding path (h < 16) ----
    dict(name="h=1",                b=1, s=64,  h=1,  d=64, n=512, topk=32),
    dict(name="h=2",                b=1, s=64,  h=2,  d=64, n=512, topk=32),
    dict(name="h=8",                b=1, s=64,  h=8,  d=64, n=512, topk=48),
    dict(name="h=15(1 short)",      b=1, s=64,  h=15, d=64, n=512, topk=48),

    # ---- batch / seqlen scaling ----
    dict(name="b=2",                b=2, s=64,  h=16, d=64, n=512, topk=48),
    dict(name="b=4",                b=4, s=32,  h=16, d=64, n=512, topk=48),
    dict(name="s=1(single query)",  b=1, s=1,   h=16, d=64, n=512, topk=48),
    dict(name="s=256",              b=1, s=256, h=16, d=64, n=512, topk=48),

    # ---- head dim variations ----
    dict(name="d=32",               b=1, s=64,  h=16, d=32, n=512, topk=48),
    dict(name="d=128",              b=1, s=64,  h=16, d=128, n=512, topk=48),

    # ---- n (KV pool) variations ----
    dict(name="n=64(small pool)",   b=1, s=64,  h=16, d=64, n=64,  topk=48),
    dict(name="n=2048(big pool)",   b=1, s=32,  h=16, d=64, n=2048, topk=64),

    # ---- semantic edge cases ----
    dict(name="sink=zeros",         b=1, s=64,  h=16, d=64, n=512, topk=48, sink_mode="zeros"),
    dict(name="dup indices",        b=1, s=64,  h=16, d=64, n=512, topk=64, dup_indices=True),
    dict(name="custom scale",       b=1, s=64,  h=16, d=64, n=512, topk=48, scale=0.05),

    # ---- multiple seeds (same shape, different data) ----
    dict(name="seed=1",             b=1, s=64,  h=16, d=64, n=512, topk=48, seed=1),
    dict(name="seed=7",             b=1, s=64,  h=16, d=64, n=512, topk=48, seed=7),
    dict(name="seed=123",           b=1, s=64,  h=16, d=64, n=512, topk=48, seed=123),
]


if __name__ == "__main__":
    results = []
    for c in CASES:
        results.append(run_case(**c))
        name, status, detail = results[-1]
        print(f"{status:14s} {name:22s} {detail}")

    n_pass = sum(1 for _, st, _ in results if st == "PASS")
    n_total = len(results)
    print(f"\n==== {n_pass}/{n_total} passed ====")
    if n_pass != n_total:
        print("Failures:")
        for name, st, detail in results:
            if st != "PASS":
                print(f"  [{st}] {name}: {detail}")
