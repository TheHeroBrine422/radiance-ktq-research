#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""audit339.py PASS (w339, diagnostic 1) -- the state audit of w326's sliding grid after round 2 (box2, CPU only):
  levels   every tensor of PASS/r01/lv and PASS/r02/lv compared with the shipped 2.50 trunk: the set of tensors (by linear key) that differ must be exactly the rounds' trained keys,
           and every round-1 tensor in r02/lv must equal r01/lv's (round 2 built on round 1, not on the shipped level);
  args     the two trainers' argument records (run.log line 1) side by side: only out / level / seed / free keys / regex may differ;
  ckpt     the trained bf16 weights (rq-*/ckpt/t.safetensors) vs the original: relative change, and the round's tensors' sha1.
Prints a JSON summary."""
import hashlib, json, os, re, sys
import torch
from safetensors import safe_open

P = sys.argv[1]; SHIP = "/data/q27/w214/lv/2.50/trunk"; MODEL = "/data/q27/models/qwen38-27b-bf16"
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue"); import fam323


def lin(name): return name.rsplit(".", 1)[0]


def tensors(path):
    with safe_open(path, "pt") as f: return {k: f.get_tensor(k) for k in f.keys()}


def diff_keys(lv, ref):
    out = set()
    for fn in sorted(os.listdir(ref)):
        if not fn.startswith("q-L"): continue
        a, b = tensors(os.path.join(lv, fn)), tensors(os.path.join(ref, fn))
        assert a.keys() == b.keys(), fn
        out |= {lin(k) for k in a if not torch.equal(a[k], b[k])}
    return out


rounds = {r: json.load(open(f"{P}/{r}/round.json"))["tags"] for r in ("r01", "r02")}
want = {r: set(fam323.keys(t)) for r, t in rounds.items()}
res = {}
d1 = diff_keys(f"{P}/r01/lv/trunk", SHIP); d2 = diff_keys(f"{P}/r02/lv/trunk", SHIP); d12 = diff_keys(f"{P}/r02/lv/trunk", f"{P}/r01/lv/trunk")
res["r01_vs_ship_ok"] = d1 == want["r01"]; res["r02_vs_ship_ok"] = d2 == want["r01"] | want["r02"]; res["r02_vs_r01_ok"] = d12 == want["r02"]
res["r01_vs_ship"] = sorted(d1); res["r02_vs_ship_extra"] = sorted(d2 - want["r01"] - want["r02"]); res["r02_vs_r01"] = sorted(d12)
args = []
for r in ("r01", "r02"):
    l = open(f"{P}/{r}/train/run.log").readline(); args.append(json.JSONDecoder().raw_decode(l[l.index("{"):])[0])
res["args_differ"] = {k: [args[0].get(k), args[1].get(k)] for k in sorted(set(args[0]) | set(args[1])) if args[0].get(k) != args[1].get(k) and k not in ("free_key", "train_tensors")}
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]; ck = {}
for r, tags in rounds.items():
    for t in tags:
        key = fam323.keys([t])[0]; tw = tensors(f"{P}/{r}/rq-{t}/ckpt/t.safetensors")[key + ".weight"]
        with safe_open(f"{MODEL}/{idx[key + '.weight']}", "pt") as f: w0 = f.get_tensor(key + ".weight")
        d = (tw.float() - w0.float()); rn = d.norm(dim=1) / w0.float().norm(dim=1)
        ck[t] = {"round": r, "rel_change": float(d.norm() / w0.float().norm()), "row_rel_max": float(rn.max()), "row_rel_p99": float(rn.quantile(0.99)),
                 "absmax_delta": float(d.abs().max()), "sha1": hashlib.sha1(tw.view(torch.int16).numpy().tobytes()).hexdigest()[:12]}
res["ckpt"] = ck
print(json.dumps(res, indent=1))
