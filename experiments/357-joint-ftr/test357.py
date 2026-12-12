#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test357.py (w357, INDEX #345): CPU tests (the VM's CPU torch is enough). Run: python3 -I test357.py
1. the scales' own schedule (qad357.scales_lr_fn) equals qad220's native WSD heal schedule (make_lr with --lr X --warmup 8 --decay-frac 0.2) step for step.
2. adam_inv = the denominator torch's Adam really divides by (one Adam step on a random vector reproduces the update); scaled_sketch / scaled_sq = sketch / |.|^2 of v * inv.
3. bnoise357 end to end on a synthetic measurement dir (scales exact, weights sketched, both metrics): known B_noise recovered inside the 90 % CI per group; the rule
   (GO only if scales and combined >= 1M in both metrics) fires as designed.
4. ana357.screen_rule: failures (abort, chat > 1.10, fixed >= 1), ranking by the fixed-eval ratio.
5. mkq357: unique tags, a tab per line, every pair job's name unique."""
import io, json, math, os, subprocess, sys, tempfile, types
from contextlib import redirect_stdout
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.argv = [sys.argv[0]]
import numpy as np
import torch
import qad357, qad350          # noqa: E402
Q = qad357.Q


def test_schedule():
    rng = np.random.default_rng(0); rows = rng.integers(9000, 16000, 160); cum = np.cumsum(rows); budget = 2e6
    last = int(np.searchsorted(cum, budget, side="left")) + 1
    ref = types.SimpleNamespace(lr=2.5e-4, warmup=8, decay_frac=0.2, lr_steps=None, decay_shape="linear")
    f_ref = Q.make_lr(ref, cum, last, Q.decay_start_step(ref, cum, budget), 0, 1)
    new = types.SimpleNamespace(scales_lr=2.5e-4, scales_warmup=8, scales_decay_frac=0.2, rows=None, budgets="2e6")
    qad357.SCH.update(cum=cum, last=last, k0=0, N=1)
    f_new, fork = qad357.scales_lr_fn(new)
    d = max(abs(f_new(s) - f_ref(s)) for s in range(last))
    assert d == 0.0, d
    assert f_new(0) == 2.5e-4 / 8 and f_new(20) == 2.5e-4 and f_new(last - 1) < 2.5e-4 * 0.05, (f_new(0), f_new(20), f_new(last - 1))
    print(f"1 schedule: scales lr == qad220 WSD on {last} steps (decay from step {fork}); lr[0] {f_new(0):.3g}, lr[last-1] {f_new(last - 1):.3g}: ok")


def test_adam():
    torch.manual_seed(1); p = torch.nn.Parameter(torch.randn(4096)); opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.99), eps=1e-8)
    for _ in range(5):
        p.grad = torch.randn(4096) * 3; p0 = p.detach().clone(); opt.step()
    st = opt.state[p]; inv = qad357.adam_inv(st, 0.99, 1e-8); mhat = st["exp_avg"] / (1 - 0.9 ** float(st["step"]))
    upd = p0 - p.detach(); pred = 1e-3 * mhat * inv          # atol: fp32 rounding of p (~1) - p_new
    assert torch.allclose(upd, pred, rtol=1e-3, atol=5e-7), float((upd - pred).abs().max())
    m = 1024; v = torch.randn(64, 4096); iv = torch.rand(64, 4096) + 0.5; sg = qad350.make_signs(v.numel(), 7)
    a = qad357.scaled_sketch(v, iv, sg, m); b = qad350.sketch(v * iv, sg, m)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-4); assert abs(qad357.scaled_sq(v, iv) / float((v * iv).double().pow(2).sum()) - 1) < 1e-6
    print("2 Adam metric: adam_inv reproduces torch Adam's step; scaled sketch / square = those of v * inv: ok")


def synth_run(d, B_s, B_w, N=600, m=4096, adam_scale=3.0, seed=0):
    """a fake qad357 measurement dir: scales s_tot = 20,000 exact; 2 weight 'tensors' of 64 x 2048 sketched at m; per doc g = n G + h, h ~ N(0, n sigma^2 I):
    B = tr Sigma_row / |G|^2 = sigma^2 D / |G|^2 -> sigma^2 = B |G|^2 / D. Adam metric: inv = adam_scale on the scales (B unchanged), 1 on the weights"""
    rng = np.random.default_rng(seed); n = rng.integers(200, 6000, N).astype(float)
    Ds, shp = 20000, (64, 2048); Dw = 2 * shp[0] * shp[1]
    Gs = rng.normal(size=Ds); Gs *= 1e-3 / np.linalg.norm(Gs); Gw = rng.normal(size=Dw); Gw *= 1e-3 / np.linalg.norm(Gw)
    ss, sw = math.sqrt(B_s * 1e-6 / Ds), math.sqrt(B_w * 1e-6 / Dw)
    signs = [qad350.make_signs(shp[0] * shp[1], 350 + j) for j in range(2)]
    inv_s = np.full(Ds, adam_scale, np.float32); fw = open(f"{d}/bn357-w.f32", "wb"); fs = open(f"{d}/bn357-s.f32", "wb"); meta = []
    for k in range(N):
        gs = (n[k] * Gs + rng.normal(size=Ds) * ss * math.sqrt(n[k])).astype(np.float32)
        gw = (n[k] * Gw + rng.normal(size=Dw) * sw * math.sqrt(n[k])).astype(np.float32).reshape(2, *shp)
        V = [torch.from_numpy(gw[j].copy()) for j in range(2)]
        sk = [qad350.sketch(v, s, m) for v, s in zip(V, signs)]
        fw.write(torch.cat(sk + sk).numpy().tobytes()); fs.write(gs.tobytes())
        sq = [qad350.dot(v, v) for v in V]
        meta.append({"n": k, "it": k, "g": "x", "i": k, "rows": int(n[k]), "windows": 1, "steps": [1, 1 + k // 10], "sq_w": sq, "sk_sq_w": [float(x.double().pow(2).sum()) for x in sk],
                     "sq_s": float((gs.astype(np.float64) ** 2).sum()), "sq_w_adam": sq, "sk_sq_w_adam": [float(x.double().pow(2).sum()) for x in sk],
                     "sq_s_adam": float(((gs.astype(np.float64) * adam_scale) ** 2).sum())})
    fw.close(); fs.close(); inv_s.tofile(f"{d}/bn357-s-inv.f32")
    with open(f"{d}/bn357.jsonl", "w") as f: f.write("".join(json.dumps(r) + "\n" for r in meta))
    json.dump({"m": m, "keys": ["w0", "w1"], "shapes": [list(shp)] * 2, "adam_from": "fake", "scales": [["s", Ds]], "s_tot": Ds}, open(f"{d}/bn357-info.json", "w"))
    k2 = adam_scale ** 2
    B_c = (ss ** 2 * Ds + sw ** 2 * Dw) / (np.linalg.norm(Gs) ** 2 + np.linalg.norm(Gw) ** 2)
    B_ca = (k2 * ss ** 2 * Ds + sw ** 2 * Dw) / (k2 * np.linalg.norm(Gs) ** 2 + np.linalg.norm(Gw) ** 2)     # the Adam metric reweights scales vs weights
    return B_c, B_ca


def run_bn(d, go):
    import bnoise357
    out = io.StringIO(); sys.argv = ["bnoise357.py", d, "--json", f"{d}/bn.json", "--go", go, "--boot", "300"]
    with redirect_stdout(out): bnoise357.main()
    return json.load(open(f"{d}/bn.json")), out.getvalue()


def test_bnoise():
    for B_s, B_w, want in ((3e6, 5e6, True), (3e5, 5e6, False)):
        with tempfile.TemporaryDirectory() as d:
            B_c, B_ca = synth_run(d, B_s, B_w); go = f"{d}/GO"; r, txt = run_bn(d, go)
            for mt in ("raw", "adam"):
                for g, B in (("scales", B_s), ("weights", B_w), ("combined", B_c if mt == "raw" else B_ca)):
                    lo, hi = r[mt][g]["ci90"]["B_pos"]
                    assert lo <= B <= hi or abs(r[mt][g]["B_pos"] / B - 1) < 0.25, (mt, g, B, r[mt][g]["B_pos"], lo, hi)
            assert abs(r["adam"]["scales"]["B_pos"] / r["raw"]["scales"]["B_pos"] - 1) < 1e-6        # a constant preconditioner leaves B unchanged
            assert r["rule"]["go"] == want and os.path.exists(go) == want, (r["rule"], want)
            print(f"3 bnoise357 (true B scales {B_s:.0e}, weights {B_w:.0e}, combined {B_c:.3g} / Adam {B_ca:.3g}): estimates "
                  + ", ".join(f"{g} {r['raw'][g]['B_pos']:.3g}" for g in ("scales", "weights", "combined")) + f"; rule {'GO' if want else 'STOP'} as designed: ok")


def test_screen():
    sys.argv = ["ana357.py"]
    import ana357
    m = {"A": {"aborted": False, "chat": 1.02, "fe": 0.95}, "B": {"aborted": True, "chat": 1.0, "fe": 0.9}, "C": {"aborted": False, "chat": 1.2, "fe": 0.9},
         "D": {"aborted": False, "chat": 1.0, "fe": 1.0}, "E": {"aborted": False, "chat": 1.09, "fe": 0.93}, "F": {"aborted": False, "chat": None, "fe": 0.9},
         "G": {"aborted": False, "chat": 0.99, "fe": 0.97}, "H": {"aborted": False, "chat": 1.0, "fe": 0.99}}
    ok, fail = ana357.screen_rule(m)
    assert ok == ["E", "A", "G", "H"] and set(fail) == {"B", "C", "D", "F"}, (ok, fail)
    print(f"4 screen rule: ranked {ok}, failed {sorted(fail)}: ok")


def test_queue():
    txt = subprocess.run([sys.executable, "-I", os.path.join(HERE, "mkq357.py")], capture_output=True, text=True, check=True).stdout
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    tags = [l.split("\t")[0] for l in lines]; assert all("\t" in l for l in lines) and len(tags) == len(set(tags))
    names = [l.split(" run ")[1].split()[0] for l in lines if "pair343.sh run" in l]; assert len(names) == len(set(names))
    print(f"5 queue: {len(lines)} lines, {len(names)} pair jobs, tags / pair names unique: ok")


if __name__ == "__main__":
    test_schedule(); test_adam(); test_bnoise(); test_screen(); test_queue(); print("ALL OK")
