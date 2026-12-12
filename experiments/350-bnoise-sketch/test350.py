#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test350.py (w350, INDEX #338): CPU tests (no model / GPU; the VM's CPU torch is enough). Run: python3 -I test350.py
1. the block count-sketch preserves inner products: on freed-tensor-sized (5120 x 6144) random pairs with cosine 0.3-0.9 (dense Gaussian and a low-rank
   'gradient-like' sum of outer products) <s_a, s_b> is within 2 % of <g_a, g_b>; error / (|g_a||g_b|) ~ 1 / sqrt(m); mean over sign seeds unbiased.
2. qad350's document path on test347's fake host: exact |g_d|^2, the stored sketch = sketch(sum of the doc's KL-sum window gradients), the prev-pair check.
3. bnoise350.est recovers a known B_noise (rows per document varying, sketched Gram) with the truth inside the 90 % bootstrap CI."""
import json, math, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "347-ftr-guards")); sys.argv = [sys.argv[0]]
import numpy as np
import torch
import qad350, bnoise350, test347          # noqa: E402

torch.manual_seed(0)


def pair(shape, cos, kind):
    if kind == "dense":
        a = torch.randn(shape); z = torch.randn(shape)
    else:                                   # low-rank: sum of 8 outer products with a few heavy rows (like a linear's gradient)
        def lr():
            u = torch.randn(shape[0], 8) * (1 + 10 * (torch.rand(shape[0], 1) < 0.01)); return u @ torch.randn(8, shape[1])
        a = lr(); z = lr()
    a = a / a.norm(); z = z - (z.flatten() @ a.flatten()) * a; z = z / z.norm()
    return a, cos * a + math.sqrt(1 - cos * cos) * z


def test_sketch():
    m = 131072; shape = (5120, 6144); worst = 0.0; errs = []
    sg = qad350.make_signs(shape[0] * shape[1], 350)
    assert set(torch.unique(sg).tolist()) == {-1, 1}
    for kind in ("dense", "lowrank"):
        for cos in (0.3, 0.6, 0.9):
            a, b = pair(shape, cos, kind); ex = qad350.dot(a, b)
            sa, sb = qad350.sketch(a, sg, m), qad350.sketch(b, sg, m); sk = float((sa.double() * sb.double()).sum())
            rel = abs(sk / ex - 1); worst = max(worst, rel); errs.append((sk - ex) / (a.norm() * b.norm()).item())
            assert rel < 0.02, (kind, cos, sk, ex)
            assert abs(float(sa.double().pow(2).sum()) / qad350.dot(a, a) - 1) < 0.03
    rms = float(np.sqrt(np.mean(np.square(errs))))
    print(f"sketch m {m}: 12 pairs (dense / low-rank, cos 0.3-0.9) worst relative inner-product error {worst:.4f} (< 0.02); error / norms rms {rms:.2e} "
          f"(1 / sqrt(m) = {1 / math.sqrt(m):.2e})")
    # unbiasedness over the sign seeds on a small tensor (orthogonal pair: the mean sketch dot -> 0, variance ~ 1 / m)
    a, b = pair((64, 512), 0.0, "dense"); vals = []
    for s in range(400):
        sg = qad350.make_signs(a.numel(), 1000 + s); vals.append(float((qad350.sketch(a, sg, 1024).double() * qad350.sketch(b, sg, 1024).double()).sum()))
    mu, se = np.mean(vals), np.std(vals) / math.sqrt(len(vals))
    assert abs(mu) < 4 * se and 0.5 / math.sqrt(1024) < np.std(vals) < 2 / math.sqrt(1024), (mu, se, np.std(vals))
    print(f"unbiased over 400 sign seeds: mean {mu:.2e} (se {se:.1e}), sd {np.std(vals):.3e} vs 1 / sqrt(m) {1 / math.sqrt(1024):.3e}")


def test_doc_path():
    out = tempfile.mkdtemp(prefix="test350-")
    T = test347.trainer(out, measure_only=True, max_steps=2, measure_from=None, spike_skip=0.0)
    T.__class__ = qad350.Trainer
    T.a.sketch_m = 64; T.a.sketch_seed = 7; T.a.out = out; qad350.CHECK_EVERY = 1
    T.meas_path = os.path.join(out, "meas347.jsonl"); T.meas_doc = {}; T.meas_grp = None; T.meas_seg = []; T.meas_target = 10 ** 9
    T.host.step = T.measure_step
    # measure_setup's sketch part (qad347's part needs the real plan)
    T.sk_sign = [qad350.make_signs(p.numel(), 7 + j) for j, p in enumerate(T.host.p)]; T.sk_prev = None; T.sk_n = 0; T.sk_t = 0.0
    T.sk_bin = os.path.join(out, "sk350.f32"); T.sk_meta = os.path.join(out, "sk350.jsonl")

    def seg(step, it, a_, b_, n_doc, m, N, g):
        T._step_no = step; T.seg_buf = [{"step": step, "g": "x", "i": it, "a": a_, "b": b_, "it": it, "n_doc": n_doc}]
        for p, gg in zip(T.host.p, g): p.grad = gg.to(torch.bfloat16)
        assert T.clip_seg_host([], m, N) == 1.0
        for a_acc, p in zip(T.host.acc, T.host.p): a_acc.add_(p.grad.float())
        for p in T.host.p: p.grad = None
    rnd = lambda: [torch.randn(p.shape) * 1e-3 for p in T.host.p]
    g1, g2, g3 = rnd(), rnd(), rnd()
    seg(1, 0, 0, 8, 16, 10, 30, g1); seg(1, 1, 0, 5, 5, 20, 30, g2); T.measure_step(0.0, 1.0)
    seg(2, 0, 8, 16, 16, 6, 6, g3); T.measure_step(0.0, 1.0)
    R = [json.loads(l) for l in open(T.sk_meta)]
    S = np.fromfile(T.sk_bin, dtype=np.float32).reshape(2, -1)
    bf = lambda t: t.to(torch.bfloat16).float()
    gB = [bf(b) * 30 for b in g2]; gA = [bf(a) * 30 + bf(c) * 6 for a, c in zip(g1, g3)]
    assert [r["it"] for r in R] == [1, 0] and R[0]["rows"] == 20 and R[1]["rows"] == 16 and R[1]["windows"] == 2
    for r, g, s in ((R[0], gB, S[0]), (R[1], gA, S[1])):
        assert all(abs(x / qad350.dot(v, v) - 1) < 1e-5 for x, v in zip(r["sq"], g))
        want = torch.cat([qad350.sketch(v, sg, 64) for v, sg in zip(g, T.sk_sign)]).numpy()
        assert np.allclose(s, want, rtol=1e-6, atol=1e-9)
    assert "chk" not in R[0] and R[1]["chk"]["prev_n"] == 0
    assert all(abs(x - qad350.dot(a, b)) < 1e-6 * (1 + abs(x)) for x, a, b in zip(R[1]["chk"]["dot"], gA, gB))
    assert all(torch.equal(p, m.detach().to(torch.bfloat16)) for p, m in zip(T.host.p, T.host.m))
    print("doc path: exact |g_d|^2 (windows summed across steps), stored sketch = sketch(g_d), prev-pair exact dot, no update")


def test_estimator():
    """per-row noise s2 in D dims: tr Sigma_row = D s2; truth B = D s2 / |G|^2 positions. Exact Gram: the truth inside the 90 % CI; sketched Gram (m 8192): within
    3 % of the exact-Gram estimate (the document bootstrap does not include the sketch's own error, ~ sqrt(2 / m) of |G|^2 + tr Sigma / N)."""
    rng = np.random.default_rng(1); D, m, N = 20000, 8192, 1000
    n = rng.integers(20, 3000, N).astype(float)
    sg = qad350.make_signs(D, 5).numpy().astype(np.float64); Dp = (D + m - 1) // m * m
    for Gnorm, s2 in ((0.02, 1e-4), (0.002, 1e-4)):          # signal-rich (B 5,000 positions) / noise-dominated (B 500,000 positions, total rows ~1.5M)
        G = rng.normal(size=D); G *= Gnorm / np.linalg.norm(G); truth = D * s2 / float(G @ G)
        g = n[:, None] * G[None] + np.sqrt(n)[:, None] * rng.normal(scale=math.sqrt(s2), size=(N, D))
        e = (g * g).sum(1)
        pe = bnoise350.summarize(g @ g.T, e, n, 400); lo, hi = pe["ci90"]["B_pos"]
        assert lo < truth < hi, (pe["B_pos"], lo, hi, truth)
        gp = np.zeros((N, Dp)); gp[:, :D] = g * sg[None]; S = gp.reshape(N, -1, m).sum(1)
        ps = bnoise350.summarize(S @ S.T, e, n, 100)
        assert abs(ps["B_pos"] / pe["B_pos"] - 1) < 0.03, (ps["B_pos"], pe["B_pos"])
        print(f"estimator: truth {truth:.0f} positions; exact Gram {pe['B_pos']:.0f} [{lo:.0f}, {hi:.0f}]; sketched (m {m}) {ps['B_pos']:.0f} "
              f"[{ps['ci90']['B_pos'][0]:.0f}, {ps['ci90']['B_pos'][1]:.0f}] (N {N}, rows / doc 20-3000)")


def main():
    test_sketch(); test_doc_path(); test_estimator(); print("test350: all passed")


if __name__ == "__main__":
    main()
