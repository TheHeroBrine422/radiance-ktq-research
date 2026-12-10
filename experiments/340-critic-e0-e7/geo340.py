#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""geo340.py (w340, critic E3 + E9-diag; CPU, after hin340.py) -> /data/q27/w340/e39/geo.json

E3 (is the dominant H_in direction the activation mean?): for out44 / o43 / out12 / down12, v1 = the top eigenvector of the calib input Hessian (the metric of faraway's
svd3 / topeig and of surg340) and, as a check, of H_fit (hin340's fit group); mu = the fit group's mean input. cos = |mu . v1| / |mu|; CV of x . v1 over the fit rows =
sqrt(v1' H_fit v1 - (mu . v1)^2) / |mu . v1|. Pass (critic, written before): cos >= 0.9 and CV <= 0.3 on >= 3 / 4 tensors.
E9 (does Adam put dW in chat-only directions?): rho(X) = ||X||^2_{H_chat} / ||X||^2_{H_train} with ||X||^2_H = tr(X H X'), H per token (= E[x x']);
H_train = H_fit (same collector, primary) and the calib Hessian / rows (secondary). X = dW (out44: w316 master; stack: down44 w306 master, up44 w323's bf16 master),
the shipped 2.50 code error (hin340's werr), and the step-0 gradient direction if a run saved it (w316 / w323 save only norms in grad0.json: reported as not available).
Pass (critic): rho(dW) >= 2 x rho(code error) on out44 and on both stack tensors. Arithmetic in fp32 (eigh, products), sums in fp64."""
import json, os, sys
import torch
from safetensors import safe_open

sys.path.insert(0, "/data/q27/w323/code/tools/qad/qad220")      # params.pt pickles qad220 classes

torch.set_num_threads(int(os.environ.get("NT", "8")))
Q = "/data/q27"; E = f"{Q}/w340/e39"; MODEL = f"{Q}/models/qwen38-27b-bf16"; HESS = f"{Q}/challenge/hessians/calib"
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
LP = "model.language_model.layers"
HN = {"out12": f"{LP}.12.linear_attn.out_proj.input", "down12": f"{LP}.12.mlp.down_proj.input", "o43": f"{LP}.43.self_attn.o_proj.input",
      "out44": f"{LP}.44.linear_attn.out_proj.input", "up44": f"{LP}.44.post_attention.input", "down44": f"{LP}.44.mlp.down_proj.input"}
KEY = {"out44": f"{LP}.44.linear_attn.out_proj", "down44": f"{LP}.44.mlp.down_proj", "up44": f"{LP}.44.mlp.up_proj"}
MASTER = {"out44": ("params", f"{Q}/w316/runs/out44/ckpt-2e+06/params.pt"), "down44": ("params", f"{Q}/w306/runs/lr1e-4/ckpt-2e+06/params.pt"),
          "up44": ("st", f"{Q}/w323/runs/S-down44-up44/rq-up44/ckpt/t.safetensors")}


def calib_h(t):
    """the calib Hessian / rows, fp32, unpacked row by row (no triu_indices: 2.4 GB of indices for the 17,408-wide down_proj input)"""
    with safe_open(f"{HESS}/{HN[t]}.safetensors", "pt", device="cpu") as f:
        n = int(f.metadata()["k"]); rows = int(f.metadata()["rows"]); u = f.get_tensor("hessian_upper")
    H = torch.empty(n, n, dtype=torch.float32); o = 0
    for i in range(n): H[i, i:] = u[o:o + n - i]; H[i:, i] = u[o:o + n - i]; o += n - i
    del u; H /= rows; return H


def top_eig(H):
    lam, V = torch.linalg.eigh((H + H.T) / 2); return float(lam[-1]), V[:, -1], float(lam.clamp_min(0).sum())


def grp(g, t):
    z = torch.load(f"{E}/{g}/{t}.pt", map_location="cpu"); return z["H"].float(), z["mu"].float(), z["n"]


def orig(key):
    with safe_open(f"{MODEL}/{idx[key + '.weight']}", "pt", device="cpu") as f: return f.get_tensor(key + ".weight").float()


def master(t):
    kind, p = MASTER[t]
    if kind == "params": return torch.load(p, map_location="cpu", weights_only=False)["state"][KEY[t] + ":m"].float()
    with safe_open(p, "pt", device="cpu") as f: return f.get_tensor(KEY[t] + ".weight").float()


def hn2(X, H): return float(((X @ H) * X).double().sum())


out = {"e3": {}, "e9": {}}
for t in ("out44", "o43", "out12", "down12"):
    Hc = calib_h(t); Hf, mu, n = grp("fit", t)
    r = {"fit_rows": n}
    for nm, Hm in (("calib", Hc), ("fit", Hf)):
        l1, v1, tr = top_eig(Hm); p = float(mu @ v1)
        r[nm] = {"lambda1_share": l1 / tr, "cos_mu_v1": abs(p) / float(mu.norm()), "cv_xv1": max(float(v1 @ Hf @ v1) - p * p, 0.0) ** 0.5 / abs(p),
                 "mu_energy_share": float(mu @ mu) / float(torch.trace(Hf))}
    r["pass"] = r["calib"]["cos_mu_v1"] >= 0.9 and r["calib"]["cv_xv1"] <= 0.3
    out["e3"][t] = r; print(t, json.dumps(r), flush=True); del Hc, Hf
out["e3_pass"] = sum(r["pass"] for r in out["e3"].values()) >= 3
for t in ("out44", "down44", "up44"):
    Hc = calib_h(t); Hf, _, _ = grp("fit", t); Hch, _, nch = grp("chat", t)
    W = orig(KEY[t]); D = master(t) - W; Er = torch.load(f"{E}/werr-{t}.pt", map_location="cpu")["E"].float()
    r = {"chat_rows": nch}
    for nm, X in (("dW", D), ("code_err", Er), ("W", W)):
        r[nm] = {"rho_fit": hn2(X, Hch) / hn2(X, Hf), "rho_calib": hn2(X, Hch) / hn2(X, Hc)}
    r["ratio_fit"] = r["dW"]["rho_fit"] / r["code_err"]["rho_fit"]; r["ratio_calib"] = r["dW"]["rho_calib"] / r["code_err"]["rho_calib"]
    r["grad0_direction"] = "not available (grad0.json stores norms only)"
    r["pass"] = r["ratio_fit"] >= 2
    out["e9"][t] = r; print(t, json.dumps(r), flush=True); del Hc, Hf, Hch, W, D, Er
out["e9_pass"] = all(out["e9"][t]["pass"] for t in ("out44", "down44", "up44"))
json.dump(out, open(f"{E}/geo.json.part", "w"), indent=1); os.replace(f"{E}/geo.json.part", f"{E}/geo.json"); print("GEO340 DONE", out["e3_pass"], out["e9_pass"])
