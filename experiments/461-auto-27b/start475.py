"""start475.py (box2, CPU): the start level = w438's K 2.5 root codes + r13g05's scales (#462), as an editable level dir (hard links)"""
import sys, torch
from safetensors.torch import load_file
from ktqar.wsp.levelio import EditableLevel, verify_level
R, M, O = "/hero/q27/w438/lv/root/trunk", "/data/q27/models/qwen38-27b-bf16", "/hero/q27/w475/lv/r13g05"
e = EditableLevel(R, M); s = load_file("/hero/q27/w500/base/r13g05.safetensors"); assert set(s) == set(e.scales) and len(s) == 800
for n, t in s.items(): k, w = n.rsplit(".", 1); e.set_scales(k, **{w: t})
e.save(O, meta={"by": "w475 start475.py: r13g05"}); print(verify_level(O, R, M)); b = EditableLevel(O, M); print("scales equal r13g05:", all(torch.equal(b.scales[n], s[n]) for n in s), "norm names", len(b.norm_names()))
