#!/usr/bin/env python3
"""cmpours380.py DIR_A DIR_B KEY.. -- two runs of OUR encoder on the same tensors (t- files): tiles / words identical, suh / svh bit-identical, per-k-tile profile."""
import sys, numpy as np
from safetensors import safe_open
a, b = sys.argv[1:3]
for key in sys.argv[3:]:
    r = {}
    for d in (a, b):
        with safe_open(f"{d}/t-{key}.safetensors", "pt") as f: r[d] = {n: f.get_tensor(f"{key}.{n}").numpy() for n in ("trellis", "suh", "svh")}
    ta, tb = r[a]["trellis"], r[b]["trellis"]; same = (ta == tb).all(-1); by = same.mean(1)
    print(f"{key[-34:]:34s} tiles {same.mean()*100:6.2f}%  suh {np.mean(r[a]['suh'].view(np.uint16)==r[b]['suh'].view(np.uint16))*100:6.2f}% svh {np.mean(r[a]['svh'].view(np.uint16)==r[b]['svh'].view(np.uint16))*100:6.2f}%  kt-last/first {by[-8:].mean()*100:5.1f}/{by[:8].mean()*100:5.1f}%")
