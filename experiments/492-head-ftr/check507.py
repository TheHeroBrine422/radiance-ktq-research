#!/usr/bin/env python3
"""check507.py OUT.json (box2, one card) -- w507 step 1.1 + 1.2.
1.1 step 0: whole-model KL on w476's judge slice (2.50 student states) of the bf16 head and the shipped head, (a) exactly as w476 / w499 read it
    (headlab.score: full teacher from the teacher's stored states) and (b) by ftr507's training loss (golden top-512 + tail); against the stored
    0.0417811 / 0.0438387 (<= 0.1 %).
1.2 gradient: ftr507.kl_grad's chunked gradient (+ the shrink term) against central finite differences of the same loss in f64, on 5 random
    directions over the whole head, 64 fit rows, W = a perturbed bf16 head (exact in bf16, so the training path's logits are exact)."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, "/hero/q27/w476/code"); import headlab as L
import ftr507 as T
from data507 import V, D, load
dev = T.dev; CH = T.CH; out = {}; t0 = time.time()

# 1.1
Wr = L.wref(); J = L.Ref("judge", Wr); XJ = L.states("s250", "judge")
Ws = T.head("shipped").half()
K = L.score(J, XJ, [(Wr, {"bf16": (None, None)}), (Ws.to(dev), {"shipped": (None, None)})]); del J
js = load("w476:judge:250@old"); js.T = None; mine = {"bf16": T.eval_set(Wr, js), "shipped": T.eval_set(Ws.to(dev), js)}
stored = {"bf16": 0.0417811, "shipped": 0.0438387}
for n in ("bf16", "shipped"):
    e, m = float(K[n].astype(np.float64).mean()), float(mine[n].astype(np.float64).mean())
    out[n] = dict(stored=stored[n], exact_headlab=e, exact_vs_stored=e / stored[n] - 1, top512_loss=m, top512_vs_stored=m / stored[n] - 1, row_corr=float(np.corrcoef(K[n], mine[n])[0, 1]), max_row_abs_diff=float(np.abs(K[n] - mine[n]).max()))
    print(n, json.dumps(out[n]), flush=True)
del Ws, mine, K; torch.cuda.empty_cache()

# 1.2
fit = load("w476:fit:250:/hero/q27/w507/allow-w476fit.json@old"); ix = np.random.default_rng(1).choice(len(fit), 64, replace=False); x, tid, tlp, pt = fit.batch(np.sort(ix), dev)[:4]
W0 = Wr; g0 = torch.Generator(device=dev).manual_seed(3)
W = torch.empty(V, D, device=dev)
for a in range(0, V, CH): W[a:a + CH] = (W0[a:a + CH].float() + 2e-3 * torch.randn(CH, D, device=dev, generator=g0) * W0[a:a + CH].float().std()).to(torch.bfloat16).float()
alpha = 3e-4
kl, g = T.kl_grad_top(x, W, tid, tlp, pt, True); x64 = x.double()
def kl64(z):
    zt = z.gather(1, tid); lse = torch.logsumexp(z, -1); zz = z.scatter(1, tid, float("-inf")); lst = torch.logsumexp(zz, -1)
    lqh = zt - lse[:, None]; lqt = lst - lse; p = tlp.double().exp(); ptc = pt.double().clamp_min(0); S = p.sum(1) + ptc
    A = (p * (tlp.double() - lqh)).sum(1) + torch.where(ptc > 0, ptc * (torch.log(ptc.clamp_min(1e-300)) - lqt), torch.zeros_like(ptc)); return (A / S - torch.log(S)).mean()
z64 = torch.empty(64, V, dtype=torch.float64, device=dev)
for a in range(0, V, CH): z64[:, a:a + CH] = x64 @ W[a:a + CH].double().T
out["kl_train_path_vs_f64"] = float(kl.double().mean() / kl64(z64) - 1); print("train-path KL / f64 KL - 1:", out["kl_train_path_vs_f64"], flush=True)
res = []
for d in range(5):
    gu = torch.Generator(device=dev).manual_seed(100 + d); zU = torch.empty_like(z64); dd = 0.0; reg_dd = 0.0; reg0 = 0.0; uu = 0.0
    for a in range(0, V, CH):
        U = torch.randn(CH, D, device=dev, generator=gu); zU[:, a:a + CH] = x64 @ U.double().T
        G = T.mm(g[:, a:a + CH].T, x); dW = W[a:a + CH] - W0[a:a + CH].float(); G += alpha * dW
        dd += float((G.double() * U.double()).sum()); reg_dd += float((dW.double() * U.double()).sum()); reg0 += float(dW.double().square().sum()); uu += float(U.double().square().sum())
    s = float(zU.std()); fd = {}
    for eps in (1e-2, 1e-3, 1e-4):
        t = eps / s; lp_ = float(kl64(z64 + t * zU)) + 0.5 * alpha * (reg0 + 2 * t * reg_dd + t * t * uu); lm_ = float(kl64(z64 - t * zU)) + 0.5 * alpha * (reg0 - 2 * t * reg_dd + t * t * uu)
        fd[eps] = (lp_ - lm_) / (2 * t)
    r = dict(direction=d, analytic_train_path=dd, fd=fd, rel_err={k: abs(dd - v) / abs(v) for k, v in fd.items()}); res.append(r); print(json.dumps(r), flush=True)
out["fd"] = res; out["fd_pass"] = all(min(r["rel_err"].values()) <= 1e-2 for r in res)
out["s"] = round(time.time() - t0, 1); json.dump(out, open(sys.argv[1] + ".part", "w"), indent=1); import os; os.replace(sys.argv[1] + ".part", sys.argv[1]); print("CHECK DONE", out["fd_pass"], flush=True)
