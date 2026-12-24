#!/usr/bin/env python3
"""dry507.py OUTDIR (CPU, seconds) -- ftr507 on a tiny fake head (V 4096, D 64, top-32 targets of a perturbed teacher head): every optimizer
path, the range test, shrinkage and the overfit mode run end to end, the KL falls, and kl_grad matches f64 finite differences."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ftr507 as T, data507
T.dev = torch.device("cpu"); T.V, T.D, T.CH = 4096, 64, 1024; V, D, K = 4096, 64, 32
g = torch.Generator().manual_seed(0); W0 = (torch.randn(V, D, generator=g) * 0.3).to(torch.bfloat16); Wt = W0.float() + 0.1 * torch.randn(V, D, generator=g)
RT = 0.05 * torch.randn(D, D, generator=g)
def fake(name, n, seed, teacher):
    """student states X; teacher = softmax(Wt X) (top-K stored) or, exact: teacher states Xt = X (I + RT) + noise read through W0 (the teacher head; learnable)"""
    gg = torch.Generator().manual_seed(seed); X = (torch.randn(n, D, generator=gg) * 2).to(torch.bfloat16); Xt = (X.float() + X.float() @ RT + 0.1 * torch.randn(n, D, generator=gg)).to(torch.bfloat16)
    lp = torch.log_softmax(Xt.float() @ W0.float().T if teacher else X.float() @ Wt.T, -1)
    tl, ti = lp.topk(K, -1); pt = (1 - tl.exp().sum(1)).clamp_min(0); doc = np.repeat(np.arange(n // 100 + 1), 100)[:n].astype(np.int32)
    return data507.RowSet(name, X, ti.int().numpy(), tl.numpy(), pt.numpy(), doc, ["a" if i % 2 else "b" for i in range(doc.max() + 1)], list(range(doc.max() + 1)), Xt if teacher else None)
SETS = {"tr": fake("tr", 6000, 1, False), "cv": fake("cv", 1000, 2, False), "trx": fake("trx", 6000, 3, True), "cvx": fake("cvx", 1000, 4, True)}
T.load = lambda s: SETS[s]; T.head = lambda s: W0.float().clone(); T.groups = lambda: torch.arange(V) % 3
x, tid, tlp, pt, _ = SETS["tr"].batch(np.arange(16), T.dev); W = W0.float() + 0.01 * torch.randn(V, D, generator=g); W = W.to(torch.bfloat16).float()
kl, gz = T.kl_grad_top(x, W, tid, tlp, pt, True); U = torch.randn(V, D, generator=g, dtype=torch.float64); x64 = x.double()
def L(Wd):
    z = x64 @ Wd.T; zt = z.gather(1, tid); lse = torch.logsumexp(z, -1); lst = torch.logsumexp(z.scatter(1, tid, float("-inf")), -1); p = tlp.double().exp(); pc = pt.double(); S = p.sum(1) + pc
    A = (p * (tlp.double() - (zt - lse[:, None]))).sum(1) + torch.where(pc > 0, pc * (torch.log(pc.clamp_min(1e-300)) - (lst - lse)), torch.zeros_like(pc)); return float((A / S - torch.log(S)).mean())
e = 1e-5; fd = (L(W.double() + e * U) - L(W.double() - e * U)) / (2 * e); an = float((T.mm(gz.T, x).double() * U).sum())
print("kl mean", float(kl.mean()), "f64", L(W.double()), "| fd", fd, "analytic", an, "rel", abs(fd - an) / abs(fd)); assert abs(fd - an) / abs(fd) < 2e-2
T.WT = W0                                                                           # exact loss: gradient vs f64 finite differences, eval_heads vs a direct f64 KL
x, _, _, _, xt = SETS["trx"].batch(np.arange(16), T.dev); kl, gz = T.kl_grad_exact(x, xt, W, True); lpt = torch.log_softmax(xt.double() @ W0.double().T, -1)
def LX(Wd): lq = torch.log_softmax(x.double() @ Wd.T, -1); return float((lpt.exp() * (lpt - lq)).sum(1).mean())
fd = (LX(W.double() + e * U) - LX(W.double() - e * U)) / (2 * e); an = float((T.mm(gz.T, x).double() * U).sum()); print("exact: kl", float(kl.mean()), "f64", LX(W.double()), "fd", fd, "analytic", an); assert abs(fd - an) / abs(fd) < 2e-2
ev = T.eval_heads([W, W0.float()], SETS["trx"].take(np.arange(16)), bs=8); print("eval_heads", float(ev[0].mean()), "f64", LX(W.double())); assert abs(ev[0].mean() / LX(W.double()) - 1) < 1e-3
out = sys.argv[1]; base = dict(train="tr", curve="cv", rows=6000, batch=64, eval_rows=1000, warm_rows=500, avg_half=1000, limit_s=600)
R = {}
for nm, c in {"adam": dict(opt="adam", lr=3e-3), "adam-shrink-cos": dict(opt="adam", lr=3e-3, shrink=30, sched="cos", ckpt=True), "psgd": dict(opt="psgd", lr=0.3),
              "range": dict(opt="adam", sched="range", lr_lo=1e-6, lr_hi=10.0), "overfit": dict(opt="adam", lr=3e-3, rows=256, epochs=40, eval_train=True, eval_rows=2560),
              "exact-adam": dict(train="trx", curve="cvx", opt="adam", lr=3e-3, curve_sub_rows=300), "exact-overfit": dict(train="trx", curve="cvx", opt="adam", lr=3e-3, rows=256, epochs=40, eval_train=True, eval_rows=2560),
              "gainbias": dict(train="trx", curve="cvx", opt="adam", lr=1e-2, param="gainbias", rows=6000), "gainbias-shrink": dict(train="trx", curve="cvx", opt="adam", lr=1e-2, param="gainbias", shrink=3000, rows=6000),
              "shrink-full": dict(train="trx", curve="cvx", opt="adam", lr=3e-3, shrink=3000, rows=6000)}.items():
    T.main({**base, **c}, f"{out}/{nm}"); s = json.load(open(f"{out}/{nm}/summary.json")); cv = [json.loads(l) for l in open(f"{out}/{nm}/curve.jsonl")]; R[nm] = (s["status"], s["kl_step0"], min(s["best_on_curve_points"]["kl"], s["final_full"]["raw"]), cv[-1].get("train_set_raw"))
for k, v in R.items(): print(k, v)
assert R["exact-adam"][2] < 0.8 * R["exact-adam"][1] and R["exact-overfit"][3] < 0.5 * R["exact-overfit"][1] and R["adam"][2] < 0.8 * R["adam"][1] and R["psgd"][2] < R["psgd"][1] and R["range"][0] == "diverged" and R["overfit"][3] < 0.5 * R["overfit"][1]
# gain + bias gradient vs f64 finite differences
gam = 0.05 * torch.randn(V, generator=g); bia = 0.05 * torch.randn(V, generator=g); x, _, _, _, xt = SETS["trx"].batch(np.arange(16), T.dev)
_, dgm, dbs = T.kl_grad_gb(x, xt, W0, gam, bia); ug = torch.randn(V, generator=g, dtype=torch.float64); ub = torch.randn(V, generator=g, dtype=torch.float64)
z0 = (x.to(torch.bfloat16).float() @ W0.float().T).double()
def LG(gm, bb): lq = torch.log_softmax(z0 * gm.exp() + bb, -1); return float((lpt.exp() * (lpt - lq)).sum(1).mean())
e = 1e-5; fd = (LG(gam.double() + e * ug, bia.double() + e * ub) - LG(gam.double() - e * ug, bia.double() - e * ub)) / (2 * e); an = float((dgm.double() * ug).sum() + (dbs.double() * ub).sum())
print("gainbias fd", fd, "analytic", an); assert abs(fd - an) / abs(fd) < 2e-2
for nm in ("gainbias", "gainbias-shrink", "shrink-full"): s = json.load(open(f"{out}/{nm}/summary.json")); print(nm, s["kl_step0"], s["final_full"], s["rule_s4"]); assert os.path.exists(f"{out}/{nm}/rows.npz")
assert R["gainbias"][2] < R["gainbias"][1]
print("DRY OK")
