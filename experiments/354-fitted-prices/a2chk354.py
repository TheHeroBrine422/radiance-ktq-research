#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""a2chk354.py OUT.json --level TRUNK --sets DIR,DIR.. --alt NAME=DIR|bf16 [--alt ..] --units MAP214.json [--model DIR] (w354) -- first-order prices from w308's A2
gradient files (G_int = dL/d wq, the full 64 layers, one file per 8-layer group) for the same candidate moves the price354 pass prices: per set, unit and alternative
<G, dW_int> / steps (KL per row; gprice308.py's dW_int = H_k diag(1/suh) (W_alt^T - W_eff) diag(1/svh) H_n / s), stacked units summed over their keys.
CPU only; each key's alternatives are decoded once and priced against every set."""
import argparse, glob, json, os, sys
import numpy as np
import torch
from safetensors import safe_open
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("QAD_PIPELINE", os.path.join(HERE, "..", "..", "tools", "pipeline")))
from rxq import deq

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--level", required=True); ap.add_argument("--sets", required=True)
ap.add_argument("--alt", action="append", default=[]); ap.add_argument("--units", required=True); ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
S = float(np.float16(4.0 * np.array([0x1EEE], np.uint16).view(np.float16)[0]))
H = deq.hadamard128("cpu"); lv = deq.Level(a.level, "cpu")
alts = []
for s in a.alt:
    n, d = s.split("=", 1); alts.append((n, None if d == "bf16" else deq.Level(d, "cpu")))
widx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
m214 = json.load(open(a.units))["weights"]; unit_of = {k: u for u, v in m214.items() for k in v["keys"]}
sets = a.sets.split(",")
gfiles = {s: sorted(glob.glob(f"{s}/G-L*-*.safetensors")) for s in sets}
steps = {s: json.load(open(gfiles[s][0].replace(".safetensors", ".json")))["steps"] for s in sets}
rows = {s: sum(json.load(open(f.replace(".safetensors", ".json")))["rows"] for f in gfiles[s]) / len(gfiles[s]) for s in sets}
fh = {}
def gget(s, key):
    for f in gfiles[s]:
        if f not in fh: fh[f] = safe_open(f, "pt")
        if key in fh[f].keys(): return fh[f].get_tensor(key).float()
    return None
res = {s: {} for s in sets}
keys = lv.keys()
for ki, key in enumerate(keys):
    if key not in unit_of: continue
    u = unit_of[key]; raw = lv.raw(key); suh = raw["suh"].float(); svh = raw["svh"].float(); Weff = lv.get(key)
    Ds = {}
    for n, al in alts:
        if al is None:
            with safe_open(f"{a.model}/{widx[key + '.weight']}", "pt") as mf: Wal = mf.get_tensor(key + ".weight").float()
        else:
            if key not in al.keys(): continue
            Wal = al.get(key)
        D = (Wal - Weff).T.contiguous(); k_, n_ = D.shape
        D = D / suh[:, None] / svh[None, :]
        D = (H @ D.reshape(k_ // 128, 128, n_)).reshape(k_, n_)
        Ds[n] = (D.reshape(k_, n_ // 128, 128) @ H).reshape(k_, n_) / S
    for s in sets:
        G = gget(s, key)
        if G is None: continue
        for n, D in Ds.items():
            res[s].setdefault(u, {}).setdefault(n, 0.0)
            res[s][u][n] += float((G * D).sum()) / steps[s]
    print(f"{ki + 1}/{len(keys)} {key}", flush=True)
json.dump({"sets": sets, "steps": steps, "rows_per_group": rows, "alts": [n for n, _ in alts], "price_per_row": res,
           "note": "first-order <G, dW> / steps = KL per row (the trainer backpropagates KL / N each step)"}, open(a.out + ".part", "w"))
os.replace(a.out + ".part", a.out)
print("A2CHK354 done", a.out)
