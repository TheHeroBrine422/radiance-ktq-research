#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""e4lvl340.py (w340, critic E4) -- the two levels of the FTR x V1.1 splice (CPU; restartable: each output has a .done).

1. V11 = the KTQ-V1.1 2.50 level: the shipped 2.50 trunk (w214/lv/2.50/trunk) with FIN25's ckpt-1e+07 scales folded in by rxq.swj.apply_level (svh *= c, suh *= r;
   the arithmetic swap222.py used to build the released v3.1 container from the same checkpoint: f16(stored f16 * multiplier)). The released build log says
   656 scale planes changed of 736; apply_level's count of changed vectors is printed next to it as a check.
2. SPLICE = V11 with round 1's 8 re-encoded tensors (w326 pass1 r01/lv/trunk; their own trellis / suh / svh / mul1) swapped in by name; every other tensor of
   those layer files and every other layer file keeps V11's bytes. Unchanged layer files are symlinks to V11's.
Checks written to OUT/splice.json: per swapped tensor, the bytes equal r01's and differ from V11's; every other tensor of the touched layer files equal to V11's."""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

Q = "/data/q27"; SHIP = f"{Q}/w214/lv/2.50/trunk"; FIN = f"{Q}/queue/runs/FIN25/ckpt-1e+07"; R01 = f"{Q}/w326/pass1/r01/lv/trunk"
OUT = f"{Q}/w340/lv"; V11 = f"{OUT}/v11-2.50/trunk"; SPL = f"{OUT}/v11-r01/trunk"
TAGS = ["down0", "down16", "down32", "down48", "out9", "out24", "o39", "out56"]
sys.path.insert(0, f"{Q}/w323/code/tools/pipeline"); sys.path.insert(0, f"{Q}/w323/code/experiments/323-break-queue")
from rxq import swj  # noqa: E402
import fam323  # noqa: E402

if not os.path.exists(f"{V11}/.done"):
    n = swj.apply_level(SHIP, FIN, V11); print("V11 built: scale vectors changed", n, "(released build: 656 planes of 736)", flush=True)
if os.path.exists(f"{SPL}/.done"): print("splice done already"); sys.exit(0)
os.makedirs(SPL, exist_ok=True)
by_layer = {}
for t in TAGS:
    arm = fam323.arm(t); by_layer.setdefault(arm["layer"], []).extend(arm["keys"])
rep = {"v11": V11, "r01": R01, "tensors": {}, "other_equal": {}}
for f in sorted(os.listdir(V11)):
    if f == ".done" or f.endswith(".part"): continue
    d = f"{SPL}/{f}"
    lf = {f"q-L{l:02d}.safetensors": l for l in by_layer}
    if f not in lf:
        if os.path.lexists(d): os.remove(d)
        os.symlink(os.path.realpath(f"{V11}/{f}"), d); continue
    keys = by_layer[lf[f]]
    with safe_open(f"{V11}/{f}", "pt") as fh: base = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
    with safe_open(f"{R01}/{f}", "pt") as fh: r1 = {k: fh.get_tensor(k) for k in fh.keys()}
    new = dict(base); n_sw = 0
    for k in base:
        if any(k.startswith(key + ".") for key in keys):
            assert base[k].dtype == r1[k].dtype and base[k].shape == r1[k].shape, k
            new[k] = r1[k]; n_sw += 1
            rep["tensors"][k] = {"differs_from_v11": not torch.equal(base[k], r1[k])}
    assert n_sw == 4 * len(keys), (f, n_sw, keys)
    if os.path.lexists(d): os.remove(d)
    save_file(new, d + ".part", metadata=md or {}); os.replace(d + ".part", d)
    with safe_open(d, "pt") as fh:
        for k in fh.keys():
            t = fh.get_tensor(k)
            if k in rep["tensors"]: rep["tensors"][k]["equals_r01"] = bool(torch.equal(t, r1[k]))
            else: rep["other_equal"][k] = bool(torch.equal(t, base[k]))
assert all(v["equals_r01"] for v in rep["tensors"].values()) and all(rep["other_equal"].values())
rep["n_swapped"] = len(rep["tensors"]); rep["n_other"] = len(rep["other_equal"])
json.dump(rep, open(f"{OUT}/splice.json", "w"), indent=1)
open(f"{SPL}/.done", "w").close()
print("SPLICE DONE", rep["n_swapped"], "tensors swapped,", rep["n_other"], "other tensors in the touched files equal V11", flush=True)
