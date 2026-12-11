#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""cmp348.py RUN_A RUN_B --json OUT [--steps 121,122] (w348) -- the 4-card vs 2-card equivalence: both runs resumed from the same state.pt and trained the
same steps (--max-steps). Compares their saved state.pt leaf by leaf (scale parameters, Adam state, the freed tensors' host masters / Adam state, gradient-norm
and clip histories): bitwise equal or not, and per differing leaf the max |a - b| and max |a - b| / max |a|; plus the train.jsonl / spike.jsonl records of
--steps (train KL, per-tag KL, gradient norm, clip, clip-doc, skip). Verdict "bitwise" when every leaf and every logged number is identical."""
import argparse, json, math, os
import torch

ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--json", required=True); ap.add_argument("--steps", default="121,122")
ap.add_argument("--base", default=None, help="the state.pt both runs started from: per changed leaf also |upd_a - upd_b| / |upd_a| (Frobenius) of the two runs' updates")
a = ap.parse_args()
steps = [int(x) for x in a.steps.split(",")]


def leaves(o, pre=""):
    if isinstance(o, dict):
        for k in sorted(o, key=str): yield from leaves(o[k], f"{pre}/{k}")
    elif isinstance(o, (list, tuple)):
        for k, v in enumerate(o): yield from leaves(v, f"{pre}[{k}]")
    else: yield pre, o


def last_recs(path, key="step"):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip(): r = json.loads(l); out[r[key]] = r
    return out


za = torch.load(f"{a.a}/state.pt", weights_only=False, map_location="cpu"); zb = torch.load(f"{a.b}/state.pt", weights_only=False, map_location="cpu")
la, lb = dict(leaves(za)), dict(leaves(zb))
l0 = dict(leaves(torch.load(a.base, weights_only=False, map_location="cpu"))) if a.base else {}
rep = {"a": a.a, "b": a.b, "leaves": len(la), "only_a": sorted(set(la) - set(lb))[:20], "only_b": sorted(set(lb) - set(la))[:20], "diff": [], "tensor_values": 0}
for k in sorted(set(la) & set(lb)):
    if k == "/st/wall": continue                                  # the trainer's wall-clock seconds
    x, y = la[k], lb[k]
    if torch.is_tensor(x) and torch.is_tensor(y):
        rep["tensor_values"] += x.numel()
        if x.shape != y.shape or x.dtype != y.dtype: rep["diff"].append({"leaf": k, "why": f"shape / dtype {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"}); continue
        if torch.equal(x, y): continue
        x, y = x.detach(), y.detach()
        d = (x.double() - y.double()).abs(); m = float(x.double().abs().max())
        rep["diff"].append({"leaf": k, "n_diff": int((x != y).sum()), "numel": x.numel(), "max_abs": float(d.max()), "max_rel": float(d.max()) / max(m, 1e-30),
                            "rel_fro": float(d.norm()) / max(float(x.double().norm()), 1e-30)})
        z0 = l0.get(k)
        if torch.is_tensor(z0) and z0.shape == x.shape:
            ua = x.double() - z0.detach().double(); rep["diff"][-1]["upd_rel_fro"] = float(d.norm()) / max(float(ua.norm()), 1e-30)
    elif x != y and not (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
        rep["diff"].append({"leaf": k, "a": repr(x)[:200], "b": repr(y)[:200]})
rep["st_a"], rep["st_b"] = za.get("st"), zb.get("st")
logs = {}
for f in ("train.jsonl", "spike.jsonl"):
    ra, rb = last_recs(f"{a.a}/{f}"), last_recs(f"{a.b}/{f}")
    for s in steps:
        x, y = ra.get(s), rb.get(s)
        if x is None or y is None: logs[f"{f}:{s}"] = {"missing": [x is None, y is None]}; continue
        keys = ("train_kl", "by", "n", "gnorm", "clip", "clip_doc", "prefix_tok") if f == "train.jsonl" else ("by", "skip", "n_skip")
        logs[f"{f}:{s}"] = {k: {"a": x.get(k), "b": y.get(k), "same": x.get(k) == y.get(k)} for k in keys}
rep["logs"] = logs
log_same = all(v.get("same", False) for r in logs.values() if "missing" not in r for v in r.values()) and not any("missing" in r for r in logs.values())
rep["verdict"] = "bitwise" if not rep["diff"] and not rep["only_a"] and not rep["only_b"] and log_same else "differs"
json.dump(rep, open(a.json + ".part", "w"), indent=1); os.replace(a.json + ".part", a.json)
print(json.dumps({"verdict": rep["verdict"], "leaves": rep["leaves"], "tensor_values": rep["tensor_values"], "n_diff_leaves": len(rep["diff"]), "log_same": log_same,
                  "worst": sorted(rep["diff"], key=lambda r: -r.get("max_rel", 0))[:5]}, indent=1))
