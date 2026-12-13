#!/usr/bin/env python3
"""assemble_arm.py --ship TRUNK --arm DIR[,DIR..] --out LEVEL -- an arm's re-encoded tensors into a copy of the shipped 2.50 trunk level (w361).
Every layer shard q-LNN.safetensors that holds a re-encoded key is rewritten (trellis / suh / svh of the key replaced; the .mul1 marker kept), all other
files symlinked to the shipped level's. The job files t-<key>.safetensors come from run361 (CPU quantizer, n = CHAIN_N) in the --arm dirs; for the writers
(attn o_proj, GDN out_proj) the job's C9 file is folded into svh as the release does ((svh.float() * c.float()).half(), requant323.py). gate / up get NO swj
refit (a GPU pass over the fit pool; the same in every arm) and attn_qg tensors get no tile CD (cannot run on chains; same in every arm).
Chained tensors (n > 1) keep their <key>.chainprev in OUT/chain/<key>.safetensors ("prev" int32 [kt, nt]) for decode_chain.
python3 assemble_arm.py --ship S --arm A --out O [--only-layers 8,35] [--copy-from-ship KEYS: keys NOT in the arm stay shipped (default)]"""
import argparse, glob, json, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser(); ap.add_argument("--ship", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs(f"{a.out}/chain", exist_ok=True)
files = {}                                                                       # key -> job file
for d in a.arm.split(","):
    for p in glob.glob(f"{d}/t-*.safetensors"): files[os.path.basename(p)[2:-len(".safetensors")]] = (p, d)
by_layer = {}
for key in files: by_layer.setdefault(int(key.split(".layers.")[1].split(".")[0]), []).append(key)
lf = {l: f"q-L{l:02d}.safetensors" for l in by_layer}
for f in os.listdir(a.ship):
    d = os.path.join(a.out, f)
    if os.path.lexists(d): os.remove(d)
    if f not in lf.values(): os.symlink(os.path.realpath(os.path.join(a.ship, f)), d)
nchain = 0
for l, keys in sorted(by_layer.items()):
    with safe_open(os.path.join(a.ship, lf[l]), "pt") as fh: old = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
    for key in keys:
        p, d = files[key]
        with safe_open(p, "pt") as s: new = {k: s.get_tensor(k) for k in s.keys()}
        for part in ("trellis", "suh", "svh"):
            v = new[f"{key}.{part}"]; o = old[f"{key}.{part}"]
            assert o.dtype == v.dtype and o.shape == v.shape, (key, part, o.dtype, v.dtype, o.shape, v.shape)
            old[f"{key}.{part}"] = v
        c9 = f"{d}/c9-{key}.safetensors"
        if os.path.exists(c9):
            with safe_open(c9, "pt") as s: c = s.get_tensor("c")
            sv = old[f"{key}.svh"]; assert c.shape == sv.shape and sv.dtype == torch.float16
            old[f"{key}.svh"] = (sv.float() * c.float()).half()
        if f"{key}.chainprev" in new:
            save_file({"prev": new[f"{key}.chainprev"].int().contiguous()}, f"{a.out}/chain/{key}.safetensors"); nchain += 1
    save_file(old, os.path.join(a.out, lf[l] + ".part"), metadata=md or {}); os.replace(os.path.join(a.out, lf[l] + ".part"), os.path.join(a.out, lf[l]))
print(f"{a.out}: {len(files)} tensors re-encoded in {len(by_layer)} layers, {nchain} chained")
