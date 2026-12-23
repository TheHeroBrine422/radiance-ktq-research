#!/usr/bin/env python3
"""ofls507.py OUT.json (box2, one card, ~2 min) -- step 1.3's floor in closed form.  The same 2,048 training rows as the overfit arms (ftr507's
seeded order on w476's fit-keep slice, model mask): 2,048 states < 5,120 dimensions, so a head exists whose logits on those rows equal the
teacher's exactly; the minimum-norm one is W = W0 + R (X X^T + eps)^-1 X, R = teacher logits - W0 logits.  Its KL on those rows (bf16 head,
as every read) is the floor the optimizers should approach; its curve-set KL shows what interpolating 2k rows does to other documents."""
import json, sys
import numpy as np, torch
import ftr507 as T
from data507 import load, V, D
dev = T.dev; T.WT = T.bf16_head(); tr = load("w476:fit:250:/hero/q27/w507/allow-w476fit.json"); order = np.random.default_rng(507).permutation(len(tr))[:2048]
trs = tr.take(np.sort(order)); X = trs.X.to(dev).float(); Xt = trs.T.to(dev); W0 = T.WT
R = (T.logits(Xt, W0) - T.logits(trs.X.to(dev), W0))                                # [n, V]
o = {"rows": len(trs), "kl_start": float(T.eval_set(W0, trs).mean())}
G = (X @ X.T).double()
for eps in (1e-6, 1e-4):
    A = torch.linalg.solve(G + eps * G.diagonal().mean() * torch.eye(len(G), dtype=torch.float64, device=dev), X.double()).float()     # (X X^T + eps)^-1 X  [n, D]
    W = W0.float().clone()
    for c in range(0, V, T.CH): W[c:c + T.CH] += R[:, c:c + T.CH].T @ A
    k = T.eval_set(W, trs); o[f"eps{eps:g}"] = dict(train_rows_kl=float(k.mean()), train_rows_kl_max=float(k.max()), rel_change=float(((W - W0.float()).norm() / W0.float().norm())))
    print(eps, o[f"eps{eps:g}"], flush=True); del W
cv = load("w476:judge:250"); o["curve_start"] = float(T.eval_set(W0, cv).mean())
W = W0.float().clone()
for c in range(0, V, T.CH): W[c:c + T.CH] += R[:, c:c + T.CH].T @ A
o["curve_eps1e-4"] = float(T.eval_set(W, cv).mean())
json.dump(o, open(sys.argv[1], "w"), indent=1); print(json.dumps(o, indent=1))
