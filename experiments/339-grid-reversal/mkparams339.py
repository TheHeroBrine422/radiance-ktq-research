#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkparams339.py OUT.pt ROUNDDIR (w339) -- a dense-read --init file from a w326 round whose params.pt was deleted: {"state": {KEY:m: fp32(bf16 trained weight)}} from
ROUNDDIR/rq-*/ckpt/t.safetensors (bf16(master) = exactly the weight the trainer's forward used, so the dense read is the trained model's forward)."""
import glob, os, sys
import torch
from safetensors.torch import load_file
out, R = sys.argv[1], sys.argv[2]; st = {}
for f in sorted(glob.glob(f"{R}/rq-*/ckpt/t.safetensors")):
    for k, v in load_file(f).items(): st[k[:-len(".weight")] + ":m"] = v.float()
assert st, R
torch.save({"state": st}, out + ".part"); os.replace(out + ".part", out); print("MKPARAMS339", out, sorted(st))
