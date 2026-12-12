#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""link354.py ARM_KTSV ARM_JOBDIR CAND_KTSV=CAND_JOBDIR [..] (w354) -- hard-link the finished candidate encodes (t-<key> / c9-<key> job outputs of the same production
quantizer, seed 0) into an arm's job dir for every key whose arm K equals the candidate's K, so quantmix327 only encodes the rest. Writes ARM_JOBDIR/link354.json."""
import json, os, sys
arm = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(sys.argv[1]) if l.strip()}
out = sys.argv[2]; os.makedirs(out, exist_ok=True); n = 0; linked = []
for spec in sys.argv[3:]:
    kt, jd = spec.split("=", 1)
    cand = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(kt) if l.strip()}
    for k, K in arm.items():
        if cand.get(k) != K or os.path.exists(f"{out}/t-{k}.safetensors"): continue
        src = f"{jd}/t-{k}.safetensors"
        if not os.path.exists(src): continue
        for pre in ("t-", "c9-"):
            for f in os.listdir(jd):
                if f.startswith(f"{pre}{k}.") or f == f"{pre}{k}.safetensors":
                    if not os.path.exists(f"{out}/{f}"): os.link(f"{jd}/{f}", f"{out}/{f}")
        linked.append(k); n += 1
json.dump({"linked": linked, "n": n, "keys": len(arm)}, open(f"{out}/link354.json", "w"))
print(f"LINK354 {n} / {len(arm)} keys linked")
