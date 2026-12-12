#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tau347.py STATE.pt LR [--beta2 0.99 --eps 1e-8] [--json OUT] (w347, INDEX #335): G2's trust-ratio scale from a host-offload FTR state (qad326 / qad343
state.pt, key snap.free_host): per freed tensor the Adam step ratio ||lr * m_hat / (sqrt(v_hat) + eps)|| / ||W|| at the state's moments and the given lr
(the peak lr: the step size the run takes on its flat part; Adam's step is gradient-scale invariant, so this is the run's typical step ratio up to how
the moments change along the run). Bias correction with the state's own Adam step count."""
import argparse, json, math
import torch
ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("lr", type=float); ap.add_argument("--beta2", type=float, default=0.99)
ap.add_argument("--eps", type=float, default=1e-8); ap.add_argument("--json", default=None); x = ap.parse_args()
z = torch.load(x.state, weights_only=False, map_location="cpu", mmap=True)
fh = z["snap"]["free_host"]; st = fh["opt"]["state"]; M = fh["master"]
out = {"state": x.state, "lr": x.lr, "step": z["st"]["step"], "tensors": []}
for k, W in enumerate(M):
    s = st[k]; n = float(s["step"]); b1, b2 = 0.9, x.beta2
    m = s["exp_avg"].float() / (1 - b1 ** n); v = s["exp_avg_sq"].float() / (1 - b2 ** n)
    u = m / (v.sqrt() + x.eps)
    un, wn = float(u.double().norm()), float(W.double().norm())
    rec = {"k": k, "shape": list(W.shape), "adam_step": n, "rms_dir": un / math.sqrt(W.numel()), "w_norm": wn, "step_ratio": x.lr * un / wn}
    out["tensors"].append(rec); print(json.dumps(rec))
if x.json: json.dump(out, open(x.json, "w"), indent=1)
