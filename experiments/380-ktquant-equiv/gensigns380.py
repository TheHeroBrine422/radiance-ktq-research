#!/usr/bin/env python3
"""gensigns380.py OUTDIR [seed_offset [all]] -- the sign vectors our encoder draws for each tensor of tensors380.txt (exllamav3 quantize.py:
su = (randn(k).sign() + 1e-5).sign() under the Hessian group's FIRST tensor's seed (finalize_capture_H), sv = the same draw of n
under the tensor's own seed, CUDA generator), as int8 +-1 files OUTDIR/<tag>/su.i8, sv.i8 for ktquant's KTQ_SIGNS_DIR patch."""
import os, sys
import numpy as np, torch
from safetensors import safe_open
from rxq import qwen35
out = sys.argv[1]; so = int(sys.argv[2]) if len(sys.argv) > 2 else 0
here = os.path.dirname(os.path.abspath(__file__))
ck = "/data/q27/models/qwen38-27b-bf16"
import json
wm = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
def shape(key):
    with safe_open(f"{ck}/{wm[key + '.weight']}", "pt") as f: return f.get_slice(key + ".weight").get_shape()
def draw(n): return (torch.randn(n, device="cuda").sign() + 1e-5).sign().to(torch.int8).cpu().numpy()
if len(sys.argv) > 3 and sys.argv[3] == "all":      # every trunk linear, dir = the full key (step 4)
    todo = [(k, k) for k in qwen35.trunk_keys(64)]
else:
    todo = [(l.split()[0], l.split()[1]) for l in open(f"{here}/tensors380.txt") if l.strip() and not l.startswith("#")]
for tag, key in todo:
    n, k = shape(key)
    seed, seed_first = qwen35.seed(key, so)
    l, gi, j, hname, gkeys = qwen35.locate(key)
    torch.manual_seed(seed_first); su = draw(k)
    if j == 0: sv = draw(n)                       # same stream: sv follows su
    else: torch.manual_seed(seed); sv = draw(n)   # quantize_exl3 reseeds with the tensor's seed; finalize is cached
    d = f"{out}/{tag}"; os.makedirs(d, exist_ok=True)
    su.tofile(f"{d}/su.i8"); sv.tofile(f"{d}/sv.i8")
    print(tag, key, "n", n, "k", k, "seed", seed, "head seed", seed_first, "hname", hname, flush=True)
