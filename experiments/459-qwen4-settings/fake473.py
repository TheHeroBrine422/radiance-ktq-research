#!/usr/bin/env python3
"""fake473.py -- plumbing test only: a K 2.5 "level" in /hero/q27/w473/t whose every layer repeats the codes of layer 3 (full attention) or 0 (linear attention). The model it makes is garbage; it shows that convert, scale patch, load and KL read work."""
import os
from safetensors.torch import load_file, save_file
W = "/hero/q27/w473"
for kind in ("level", "scales"):
    d = f"{W}/t/enc/{kind}-K2.5"; os.makedirs(d, exist_ok=True)
    for L in range(40):
        s = 3 if L % 4 == 3 else 0; t = load_file(f"{W}/enc/{kind}-K2.5/layer-{s:02d}.safetensors"); save_file({k.replace(f".layers.{s}.", f".layers.{L}."): v for k, v in t.items()}, f"{d}/layer-{L:02d}.safetensors")
for kind in ("level", "scales"):
    os.makedirs(f"{W}/t/enc/{kind}-K4", exist_ok=True); p = f"{W}/t/enc/{kind}-K4/head.safetensors"; os.path.lexists(p) or os.symlink(f"{W}/enc/{kind}-K4/head.safetensors", p)
