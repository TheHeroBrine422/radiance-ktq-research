#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mklevel339.py OUT --base TRUNK --src TRUNK --tags T1,T2,.. (w339) -- OUT = BASE with every tensor of the tags' linears (trellis / suh / svh / mul1) copied from SRC
(e.g. round 2's re-encoded tensors, C9 already folded, onto the shipped trunk). Untouched layer files are symlinked to BASE's real files; touched ones are rewritten (.part
then renamed). Asserts that every copied tensor exists in both and differs from BASE (a copy that changes nothing is a mistake). Restartable (OUT/.mk339 marker last)."""
import argparse, json, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue"); import fam323

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--base", required=True); ap.add_argument("--src", required=True); ap.add_argument("--tags", required=True)
a = ap.parse_args()
if os.path.exists(f"{a.out}/.mk339"): print("exists", a.out); sys.exit(0)
keys = fam323.keys(a.tags.split(","))
by_layer = {}
for k in keys: by_layer.setdefault(int(k.split("layers.")[1].split(".")[0]), []).append(k)
os.makedirs(a.out, exist_ok=True)
for f in os.listdir(a.base):
    d = os.path.join(a.out, f)
    if os.path.lexists(d): os.remove(d)
    if not (f.startswith("q-L") and int(f[3:5]) in by_layer): os.symlink(os.path.realpath(os.path.join(a.base, f)), d)
rec = {}
for li, ks in sorted(by_layer.items()):
    fn = f"q-L{li:02d}.safetensors"
    with safe_open(os.path.join(a.base, fn), "pt") as fh: t = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
    with safe_open(os.path.join(a.src, fn), "pt") as fh:
        for k in ks:
            names = [n for n in fh.keys() if n.startswith(k + ".")]; assert names, (k, "not in src")
            ch = False
            for n in names:
                v = fh.get_tensor(n); assert n in t and t[n].shape == v.shape and t[n].dtype == v.dtype, n
                ch |= not torch.equal(t[n], v); t[n] = v
            assert ch, f"{k}: src equals base (nothing copied)"
            rec[k] = names
    save_file(t, os.path.join(a.out, fn + ".part"), metadata=md or {}); os.replace(os.path.join(a.out, fn + ".part"), os.path.join(a.out, fn))
json.dump({"base": a.base, "src": a.src, "tags": a.tags, "copied": rec}, open(f"{a.out}/mk339.json", "w"), indent=1)
open(f"{a.out}/.mk339", "w").close(); print("MKLEVEL339", a.out, len(rec), "linears")
