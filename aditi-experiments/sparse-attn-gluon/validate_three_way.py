"""
Three-way validation of DeepSeek-V4-Flash sparse attention:

  - PyTorch reference  (FP32 ground truth of the algorithm)
  - TileLang kernel    (the official reference kernel we are porting FROM)
  - Gluon kernel       (our port)

For each test case we compare:
  gluon    vs pytorch-ref   (is the port algorithmically correct?)
  tilelang vs pytorch-ref   (does the reference kernel match ground truth?)
  gluon    vs tilelang      (does the port match the reference kernel directly?)

Neither kernel file is modified; both are imported.
Each case is isolated in try/except so one failure does not abort the rest.
"""

import torch

from dsv4_sparse_attn_gluon_kernel_baseline_v1 import sparse_attn as gluon_sparse_attn
from dsv4_sparse_attn_tilelang_kernel import sparse_attn as tilelang_sparse_attn


def sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale):
    b, s, h, d = q.shape
    if softmax_scale is None:
        softmax_scale = (1.0 / d) ** 0.5

    q_f = q.float()
    kv_f = kv.float()
    sink_f = attn_sink.float()
    out = torch.zeros_like(q_f)

    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si].long()
            kv_g = kv_f[bi, idxs]
            q_heads = q_f[bi, si]

            scores = torch.matmul(q_heads, kv_g.T) * softmax_scale
            scores_max = scores.max(dim=1, keepdim=True).values
            exp_scores = torch.exp(scores - scores_max)
            sink_contrib = torch.exp(sink_f - scores_max.squeeze(1))
            denom = exp_scores.sum(dim=1) + sink_contrib
            out[bi, si] = torch.matmul(exp_scores, kv_g) / denom[:, None]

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
        distinct = max(1, n // 8)
        topk_idxs = torch.randint(0, distinct, (b, s, topk), dtype=torch.int32, device="cuda")
    else:
        topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32, device="cuda")
    return q, kv, attn_sink, topk_idxs


def _maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()


def _close(a, b, atol, rtol):
    try:
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        return True
    except AssertionError:
        return False


def run_case(name, b, s, h, d, n, topk, seed=0, sink_mode="random",
             scale=None, dup_indices=False, atol=1e-2, rtol=1e-2):
    # scale must be concrete for TileLang (it takes softmax_scale positionally, no None default here)
    concrete_scale = scale if scale is not None else (1.0 / d) ** 0.5
    try:
        q, kv, attn_sink, topk_idxs = make_inputs(b, s, h, d, n, topk, seed, sink_mode, dup_indices)

        ref = sparse_attn_reference(q, kv, attn_sink, topk_idxs, softmax_scale=concrete_scale)
        gl_out = gluon_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=concrete_scale)
        tl_out = tilelang_sparse_attn(q, kv, attn_sink, topk_idxs, concrete_scale)
        torch.cuda.synchronize()

        g_vs_ref = _maxdiff(gl_out, ref)
        t_vs_ref = _maxdiff(tl_out, ref)
        g_vs_t = _maxdiff(gl_out, tl_out)

        ok_g_ref = _close(gl_out, ref, atol, rtol)
        ok_t_ref = _close(tl_out, ref, atol, rtol)
        ok_g_t = _close(gl_out, tl_out, atol, rtol)

        status = "PASS" if (ok_g_ref and ok_t_ref and ok_g_t) else "FAIL"
        detail = (f"g/ref={g_vs_ref:.2e}{'' if ok_g_ref else '!'} "
                  f"t/ref={t_vs_ref:.2e}{'' if ok_t_ref else '!'} "
                  f"g/t={g_vs_t:.2e}{'' if ok_g_t else '!'}")
        return (name, status, detail)
    except Exception as e:
        return (name, "ERROR", f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")


CASES = [
    dict(name="baseline",          b=1, s=128, h=16, d=64, n=512, topk=32),
    dict(name="topk=1",           b=1, s=64,  h=16, d=64, n=512, topk=1),
    dict(name="topk=63(1 short)", b=1, s=64,  h=16, d=64, n=512, topk=63),
    dict(name="topk=64(=BLOCK)",  b=1, s=64,  h=16, d=64, n=512, topk=64),
    dict(name="topk=65(1 over)",  b=1, s=64,  h=16, d=64, n=512, topk=65),
    dict(name="topk=96(1.5 blk)", b=1, s=64,  h=16, d=64, n=512, topk=96),
    dict(name="topk=200(odd)",    b=1, s=64,  h=16, d=64, n=512, topk=200),
    dict(name="topk=512(=n)",     b=1, s=16,  h=16, d=64, n=512, topk=512),
    dict(name="h=1",              b=1, s=64,  h=1,  d=64, n=512, topk=32),
    dict(name="h=8",              b=1, s=64,  h=8,  d=64, n=512, topk=48),
    dict(name="h=15(1 short)",    b=1, s=64,  h=15, d=64, n=512, topk=48),
    dict(name="b=2",              b=2, s=64,  h=16, d=64, n=512, topk=48),
    dict(name="b=4",              b=4, s=32,  h=16, d=64, n=512, topk=48),
    dict(name="s=1",              b=1, s=1,   h=16, d=64, n=512, topk=48),
    dict(name="s=256",            b=1, s=256, h=16, d=64, n=512, topk=48),
    dict(name="d=32",             b=1, s=64,  h=16, d=32, n=512, topk=48),
    dict(name="d=128",            b=1, s=64,  h=16, d=128, n=512, topk=48),
    dict(name="n=64",             b=1, s=64,  h=16, d=64, n=64,  topk=48),
    dict(name="n=2048",           b=1, s=32,  h=16, d=64, n=2048, topk=64),
    dict(name="sink=zeros",       b=1, s=64,  h=16, d=64, n=512, topk=48, sink_mode="zeros"),
    dict(name="dup indices",      b=1, s=64,  h=16, d=64, n=512, topk=64, dup_indices=True),
    dict(name="custom scale",     b=1, s=64,  h=16, d=64, n=512, topk=48, scale=0.05),
    dict(name="seed=7",           b=1, s=64,  h=16, d=64, n=512, topk=48, seed=7),
    dict(name="seed=123",         b=1, s=64,  h=16, d=64, n=512, topk=48, seed=123),
]


if __name__ == "__main__":
    print("legend: g=gluon  t=tilelang  ref=pytorch;  '!' marks a comparison that exceeded tol\n")
    results = []
    for c in CASES:
        results.append(run_case(**c))
        name, status, detail = results[-1]
        print(f"{status:6s} {name:20s} {detail}")

    n_pass = sum(1 for _, st, _ in results if st == "PASS")
    print(f"\n==== {n_pass}/{len(results)} passed ====")
    if n_pass != len(results):
        print("Non-passing cases:")
        for name, st, detail in results:
            if st != "PASS":
                print(f"  [{st}] {name}: {detail}")
