#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""surg340.py (w340, critic E2) -- post-hoc surgery on an FTR delta dW = M - W (trained master minus the bf16 original), CPU.

Truncation in the H_in-weighted metric (faraway's svd3 metric: ||X||_H^2 = tr(X H X^T), H = the calib input Hessian of the tensor):
  the best rank-r approximation of dW H^(1/2) is U_r U_r^T dW H^(1/2), so P_r(dW) = U_r U_r^T dW with U_r the top-r eigenvectors of G = dW H dW^T
  (no H^(-1/2) needed: a left projection of dW onto the output directions that carry its H-energy).
Arms (W' = W + P(dW), written as qad-style params files {"state": {KEY:m: fp32}} that requant323.py --params reads):
  out44 (w316 out44 master, fp32 params.pt): full (the reference master itself: a pipeline determinism check), rank1, rank16, a05 (0.5 dW);
  stack = S-down44-up44 (down44: w306 lr1e-4 master fp32 = the base level of every S-down44-* arm; up44: the bf16 master w323 saved in rq-up44/ckpt):
  rank16, a05 (each of the two deltas truncated / shrunk against its own original and H).
OUT = /data/q27/w340/e2/params-<arm>-<tag>.pt and /data/q27/w340/e2/surg.json (H-energy kept per arm, Frobenius norms, faraway's top-1 / top-16 shares)."""
import json, os, sys
import torch
from safetensors import safe_open

sys.path.insert(0, "/data/q27/w323/code/tools/qad/qad220")      # params.pt pickles qad220 classes

torch.set_num_threads(int(os.environ.get("NT", "8")))
Q = "/data/q27"; MODEL = f"{Q}/models/qwen38-27b-bf16"; HESS = f"{Q}/challenge/hessians/calib"; OUT = f"{Q}/w340/e2"; os.makedirs(OUT, exist_ok=True)
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
L = "model.language_model.layers.44"
SRC = {"out44": (f"{L}.linear_attn.out_proj", "params", f"{Q}/w316/runs/out44/ckpt-2e+06/params.pt", f"{L}.linear_attn.out_proj.input"),
       "down44": (f"{L}.mlp.down_proj", "params", f"{Q}/w306/runs/lr1e-4/ckpt-2e+06/params.pt", f"{L}.mlp.down_proj.input"),
       "up44": (f"{L}.mlp.up_proj", "st", f"{Q}/w323/runs/S-down44-up44/rq-up44/ckpt/t.safetensors", f"{L}.post_attention.input")}
ARMS = {"out44": ["full", "rank1", "rank16", "a05"], "down44": ["rank16", "a05"], "up44": ["rank16", "a05"]}


def orig(key):
    with safe_open(f"{MODEL}/{idx[key + '.weight']}", "pt", device="cpu") as f: return f.get_tensor(key + ".weight").double()


def master(tag):
    key, kind, p, _ = SRC[tag]
    if kind == "params": return torch.load(p, map_location="cpu", weights_only=False)["state"][key + ":m"].double()
    with safe_open(p, "pt", device="cpu") as f: return f.get_tensor(key + ".weight").double()


def hess(name):
    with safe_open(f"{HESS}/{name}.safetensors", "pt", device="cpu") as f:
        n = int(f.metadata()["k"]); rows = int(f.metadata()["rows"]); u = f.get_tensor("hessian_upper").double()
    iu = torch.triu_indices(n, n); H = torch.zeros(n, n, dtype=torch.float64); H[iu[0], iu[1]] = u; del u
    H = H + H.T - torch.diag(H.diagonal()); return H / rows


def henergy(X, H): return float(((X @ H) * X).sum())


rep = json.load(open(f"{OUT}/surg.json")) if os.path.exists(f"{OUT}/surg.json") else {}
for tag, arms in ARMS.items():
    if all(os.path.exists(f"{OUT}/params-{a}-{tag}.pt") for a in arms) and tag in rep: continue
    key, _, src, hn = SRC[tag]
    W = orig(key); M = master(tag); D = M - W; H = hess(hn)
    G = D @ H @ D.T; s2, U = torch.linalg.eigh((G + G.T) / 2); s2 = s2.flip(0).clamp_min(0); U = U.flip(1)
    tot = float(s2.sum())
    r = {"key": key, "master": src, "hess": hn, "shape": list(D.shape), "rel_frob": float(D.norm() / W.norm()), "H_energy_dW": tot,
         "H_energy_W": henergy(W, H), "rel_H": (tot / henergy(W, H)) ** 0.5,
         "top_share": {str(k): float(s2[:k].sum() / tot) for k in (1, 4, 16, 64, 256)}, "arms": {}}
    for a in arms:
        if a == "full": P = D
        elif a.startswith("rank"):
            k = int(a[4:]); Ur = U[:, :k]; P = Ur @ (Ur.T @ D)
        elif a == "a05": P = 0.5 * D
        r["arms"][a] = {"H_energy_kept": henergy(P, H) / tot, "frob_kept": float(P.norm() / D.norm()), "rel_frob_vs_W": float(P.norm() / W.norm())}
        Mp = (W + P).float() if a != "full" else M.float()
        torch.save({"state": {key + ":m": Mp.contiguous()}, "w340": {"tag": tag, "arm": a, "src": src}}, f"{OUT}/params-{a}-{tag}.pt.part")
        os.replace(f"{OUT}/params-{a}-{tag}.pt.part", f"{OUT}/params-{a}-{tag}.pt")
    rep[tag] = r; print(json.dumps({tag: {k: v for k, v in r.items() if k != "shape"}}), flush=True)
    json.dump(rep, open(f"{OUT}/surg.json.part", "w"), indent=1); os.replace(f"{OUT}/surg.json.part", f"{OUT}/surg.json")
    del W, M, D, H, G, U
print("SURG340 DONE", flush=True)
