#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test347.py (w347, INDEX #335): CPU unit tests of qad347's guard logic on a fake host-offload state (no model, no GPU; the VM's CPU torch is enough):
G2 cap exactness + off = plain Adam bitwise, G5 rollback restores the masters + Adam state from before the last applied update, G6 returns factor 1 while
counting the would-clip, G3 rho (value / gradient / continuity), G4 weights' row-weighted mean 1. Run: python3 -I test347.py"""
import json, math, os, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.argv = [sys.argv[0]]
import torch
import qad347                     # noqa: E402

torch.manual_seed(0)


class FakeHost:
    """qad343.HostFreeCards' interface on CPU: fp32 masters m, 'card' bf16 copies p, accumulators acc, Adam, step / load / wait / discard"""
    def __init__(self, shapes):
        self.p = [torch.randn(s).to(torch.bfloat16) for s in shapes]
        self.m = [p.float().requires_grad_(True) for p in self.p]
        self.acc = [torch.zeros_like(m, requires_grad=False) for m in self.m]
        self.buf = [[torch.empty(p.shape, dtype=torch.bfloat16) for p in self.p] for _ in range(2)]
        self.opt = torch.optim.Adam([{"params": self.m}], lr=1e-4, betas=(0.9, 0.99), eps=1e-8)

    def wait(self): pass

    @torch.no_grad()
    def step(self, lr, f):
        for m, a in zip(self.m, self.acc):
            if f != 1.0: a.mul_(f)
            m.grad = a
        self.opt.param_groups[0]["lr"] = lr; self.opt.step()
        for j, (p, m) in enumerate(zip(self.p, self.m)): self.buf[0][j].copy_(m); p.copy_(self.buf[0][j])
        for m, a in zip(self.m, self.acc): m.grad = None; a.zero_()

    @torch.no_grad()
    def load(self, z):
        for m, v in zip(self.m, z["master"]): m.copy_(v)
        self.opt.load_state_dict(z["opt"])
        for j, (p, m) in enumerate(zip(self.p, self.m)): self.buf[0][j].copy_(m); p.copy_(self.buf[0][j])

    def seg_sqnorm(self): return 0.0


def trainer(out, **flags):
    a = types.SimpleNamespace(trust_ratio=0.0, spike_rollback=False, no_clip_doc=False, huber_row_cap=0.0, doc_weight=0.0, spike_skip=5.0, clip_doc=3.0, out=out,
                              measure_only=False, measure_from=None, max_steps=0)
    for k, v in flags.items(): setattr(a, k, v)
    T = object.__new__(qad347.Trainer)
    T.a = a; T.host = FakeHost([(64, 32), (16, 48)]); T._host_step = T.host.step; T.host.step = T.host_step
    T.keys = ["t0", "t1"]; T.prev = None; T.n_rollback = 0; T.n_cap = 0; T._step_no = 1
    T.d = types.SimpleNamespace(rank=0); T.log = lambda s: None
    T.tix = {"x": 0}; T.spike_ema = {}; T.spike_n = {}; T.n_spike = 0; T.spike_path = os.path.join(out, "spike.jsonl")
    T.Ps = []; T.seg_hist = []; T.nclip_doc = 0
    return T


def grad(T, scale=1.0):
    for a in T.host.acc: a.copy_(torch.randn_like(a) * scale)


def snap(T): return [m.detach().clone() for m in T.host.m], json.dumps({k: {n: v.tolist() if torch.is_tensor(v) else v for n, v in s.items()} for k, s in T.host.opt.state_dict()["state"].items()})


def main():
    out = tempfile.mkdtemp(prefix="test347-")
    # off = plain Adam bitwise (the extra logging only reads)
    torch.manual_seed(1); A = trainer(out); torch.manual_seed(1); B = trainer(out)
    for T in (A, B): torch.manual_seed(2); grad(T)
    for m, n in zip(A.host.m, B.host.m): assert torch.equal(m, n)
    A.host_step(1e-3, 1.0); B._host_step(1e-3, 1.0)
    assert all(torch.equal(m, n) for m, n in zip(A.host.m, B.host.m)), "off != plain step"
    print("off: bitwise = plain Adam step")
    # G2: capped tensors move by exactly tau x ||W||, the card copy follows the master
    tau = 1e-3; T = trainer(out, trust_ratio=tau); grad(T)
    w0 = [m.detach().clone() for m in T.host.m]; T.host_step(1e-2, 1.0)
    for j, (m, b) in enumerate(zip(T.host.m, w0)):
        r = float((m - b).norm() / b.norm())
        assert abs(r - tau) < 1e-6, (j, r); assert torch.equal(T.host.p[j], m.detach().to(torch.bfloat16))
    print(f"G2: step ratio after the cap = tau ({tau}) on both tensors, caps {T.n_cap}")
    T = trainer(out, trust_ratio=1.0); grad(T); w0 = [m.detach().clone() for m in T.host.m]; T.host_step(1e-4, 1.0)
    assert T.n_cap == 0; print("G2: no cap below tau")
    # G5: spike at step 3 -> state from before step 2's update
    T = trainer(out, spike_rollback=True)
    for s in (1, 2):
        T._step_no = s; grad(T)
        if s == 2: before2 = snap(T)
        T.host_step(1e-3, 1.0)
    after2 = snap(T); assert not torch.equal(after2[0][0], before2[0][0])
    T.spike_ema = {"x": 0.01}; T.spike_n = {"x": 5}; T._step_no = 3
    skip = T.spike_check(torch.tensor([10.0, 256.0], dtype=torch.float64))      # KL 10 / 256 rows = 0.039 = 3.9 x EMA -> no skip
    assert not skip and T.n_rollback == 0
    T.spike_ema = {"x": 0.001}; skip = T.spike_check(torch.tensor([10.0, 256.0], dtype=torch.float64))
    assert skip and T.n_rollback == 1 and T.prev is None
    now = snap(T)
    assert all(torch.equal(x, y) for x, y in zip(now[0], before2[0])) and now[1] == before2[1], "rollback != the state before step 2's update"
    assert all(torch.equal(p, m.detach().to(torch.bfloat16)) for p, m in zip(T.host.p, T.host.m))
    skip = T.spike_check(torch.tensor([10.0, 256.0], dtype=torch.float64)); assert skip and T.n_rollback == 1
    print("G5: spike -> masters + Adam state = before the last applied update (step 2), card copy restored; a second spike rolls back nothing")
    # G6: the parent's would-clip is counted, the factor is 1
    T = trainer(out, no_clip_doc=True); T.seg_hist = [1.0] * 40
    T.host.seg_sqnorm = lambda: 100.0 ** 2
    f = T.clip_seg_host([], 10, 10); assert f == 1.0 and T.nclip_doc == 1
    T2 = trainer(out); T2.seg_hist = [1.0] * 40; T2.host.seg_sqnorm = lambda: 100.0 ** 2
    f2 = T2.clip_seg_host([], 10, 10); assert abs(f2 - 0.03) < 1e-9 and T2.nclip_doc == 1
    print(f"G6: factor 1.0 (clip-doc on would give {f2:.3f}), would-clip counted")
    # G3: rho
    Tc = 0.5; v = torch.tensor([0.1, 0.5, 1.0, 5.0], requires_grad=True); rho, n = qad347.huber_rho(v, Tc); rho.sum().backward()
    assert n == 2 and torch.allclose(rho[:2], v[:2]) and abs(float(rho[2]) - Tc * (1 + math.log(2))) < 1e-6
    assert torch.allclose(v.grad, torch.tensor([1.0, 1.0, 0.5, 0.1]))
    r0, n0 = qad347.huber_rho(v.detach(), math.inf); assert n0 == 0 and torch.equal(r0, v.detach())
    print("G3: rho = k below T, T(1 + ln(k / T)) above, gradient min(1, T / k), no cap before the history")
    # G4: weights
    kd = {("g", i): x for i, x in enumerate([0.001, 0.01, 0.05, 0.2, 1.0])}; rows = {k: 100 * (i + 1) for i, k in enumerate(kd)}
    w, floor, z = qad347.doc_weights(kd, rows, 0.5, 0.25)
    assert abs(floor - 0.25 * 0.05) < 1e-12 and abs(sum(rows[k] * w[k] for k in w) / sum(rows.values()) - 1) < 1e-12
    assert w[("g", 0)] > w[("g", 4)]
    print(f"G4: row-weighted mean 1, floor {floor}, w {[round(w[k], 3) for k in kd]}")
    # measure mode: window / document records on a fake host (doc A: 2 windows over steps 1-2, doc B: one window in step 1)
    T = trainer(out, measure_only=True, max_steps=2, measure_from=None, spike_skip=0.0)
    T.meas_path = os.path.join(out, "meas347.jsonl"); T.meas_doc = {}; T.meas_grp = None; T.meas_seg = []; T.meas_target = 10 ** 9
    T.host.step = T.measure_step
    gA = []; gB = None
    def seg(step, it, a_, b_, n_doc, m, N, g):
        T._step_no = step; T.seg_buf = [{"step": step, "g": "x", "i": it, "a": a_, "b": b_, "it": it, "n_doc": n_doc}]
        for p, gg in zip(T.host.p, g): p.grad = gg.to(torch.bfloat16)
        assert T.clip_seg_host([], m, N) == 1.0
        for a_acc, p in zip(T.host.acc, T.host.p): a_acc.add_(p.grad.float())          # what HostFree.flush adds (factor 1)
        for p in T.host.p: p.grad = None
    rnd = lambda: [torch.randn(p.shape) * 1e-3 for p in T.host.p]
    g1, g2, g3 = rnd(), rnd(), rnd()
    seg(1, 0, 0, 8, 16, 10, 30, g1); seg(1, 1, 0, 5, 5, 20, 30, g2); T.measure_step(0.0, 1.0)
    T.meas_target = 1                                                                 # close the group at doc A's end
    seg(2, 0, 8, 16, 16, 6, 6, g3); T.measure_step(0.0, 1.0)
    R = [json.loads(l) for l in open(T.meas_path)]
    st1 = [r for r in R if r["kind"] == "step"][0]
    bf = lambda t: t.to(torch.bfloat16).float()
    want = [float(((bf(a) + bf(b)) ** 2).sum()) for a, b in zip(g1, g2)]
    assert all(abs(x - y) / y < 1e-4 for x, y in zip(st1["G_sq"], want)), (st1["G_sq"], want)
    w1 = [float((bf(a) * 30 / 10).pow(2).sum()) for a in g1]; assert all(abs(x - y) / y < 1e-3 for x, y in zip(st1["segs"][0]["sq"], w1))
    grp = [r for r in R if r["kind"] == "group"][0]
    dA = [d for d in grp["docs"] if d["it"] == 0][0]; dB = [d for d in grp["docs"] if d["it"] == 1][0]
    wantA = [float(((bf(a) * 30 + bf(c) * 6) / 16).pow(2).sum()) for a, c in zip(g1, g3)]
    assert dA["rows"] == 16 and dA["windows"] == 2 and all(abs(x - y) / y < 1e-4 for x, y in zip(dA["sq"], wantA)), (dA, wantA)
    wantG = [float(((bf(a) * 30 + bf(b) * 30 + bf(c) * 6) / 36).pow(2).sum()) for a, b, c in zip(g1, g2, g3)]
    assert all(abs(x - y) / y < 1e-4 for x, y in zip(grp["G_sq"], wantG)) and dB["rows"] == 20
    assert all(torch.equal(p, m.detach().to(torch.bfloat16)) for p, m in zip(T.host.p, T.host.m)) and all(float(a.abs().sum()) == 0 for a in T.host.acc)
    print("measure: window |g|^2 / step |G|^2 / document |g_doc|^2 (windows summed across steps) / group |G|^2 exact; no update")
    # the estimator recovers a known B_noise (units: G + N(0, s^2 I) in d dims -> B_noise = d s^2 / |G|^2)
    import numpy as np, bnoise347
    rng = np.random.default_rng(0); d = 400; G = rng.normal(size=d); G *= 1.0 / np.linalg.norm(G); s2 = 0.05; truth = d * s2
    bat = []
    for _ in range(300):
        U = G + rng.normal(scale=s2 ** 0.5, size=(8, d)); bat.append(((U ** 2).sum(1).tolist(), float((U.mean(0) ** 2).sum()), [100] * 8))
    e = bnoise347.estimate(bat)
    assert abs(e["B_noise_units"] / truth - 1) < 0.1 and e["B_noise_units_ci90"][0] < truth < e["B_noise_units_ci90"][1] and abs(e["B_noise_positions"] / (truth * 100) - 1) < 0.1, (e, truth)
    print(f"bnoise: estimate {e['B_noise_units']:.2f} [{e['B_noise_units_ci90'][0]:.2f}, {e['B_noise_units_ci90'][1]:.2f}] vs truth {truth:.2f} units")
    print("test347: all passed")


if __name__ == "__main__":
    main()
