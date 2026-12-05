#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""hash298.py LEVEL_A LEVEL_B [out.json] -- w298: which trunk tensors differ between two levels (per-tensor sha256 of trellis / suh / svh / marker);
same real file = identical. The arm-hygiene check: ALT vs the release differs in exactly the freed tensors, CTL = the release."""
import hashlib, json, os, sys
from safetensors import safe_open
A, B = sys.argv[1:3]
diff, same, total = [], 0, 0
for f in sorted(x for x in os.listdir(A) if x.startswith("q-") and x.endswith(".safetensors")):
    pa, pb = os.path.realpath(os.path.join(A, f)), os.path.realpath(os.path.join(B, f))
    with safe_open(pa, "pt") as fa, safe_open(pb, "pt") as fb:
        ka, kb = sorted(fa.keys()), sorted(fb.keys()); assert ka == kb, f
        for k in ka:
            total += 1
            if pa == pb: same += 1; continue
            ha = hashlib.sha256(fa.get_tensor(k).numpy().tobytes()).hexdigest(); hb = hashlib.sha256(fb.get_tensor(k).numpy().tobytes()).hexdigest()
            if ha == hb: same += 1
            else: diff.append(k)
tens = sorted({k.rsplit(".", 1)[0] for k in diff})
r = {"A": A, "B": B, "tensors_compared": total, "identical": same, "differing_arrays": len(diff), "differing_tensors": tens}
print(json.dumps(r, indent=1))
if len(sys.argv) > 3: json.dump(r, open(sys.argv[3], "w"), indent=1)
