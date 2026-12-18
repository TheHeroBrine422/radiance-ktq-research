#!/usr/bin/env python3
"""extract_keys.py CKPT OUT_DIR REGEX -- the checkpoint tensors whose name matches REGEX into one model.safetensors (rxq.quant.Ckpt reads a single file without an index)."""
import json, os, re, sys
from safetensors import safe_open
from safetensors.torch import save_file
ck, out, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
wm = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
keys = sorted(k for k in wm if rx.search(k))
t = {}
for k in keys:
    with safe_open(f"{ck}/{wm[k]}", "pt", device="cpu") as f: t[k] = f.get_tensor(k)
os.makedirs(out, exist_ok=True)
save_file(t, f"{out}/model.safetensors.part", metadata={"format": "pt"}); os.replace(f"{out}/model.safetensors.part", f"{out}/model.safetensors")
print("wrote", len(keys), "tensors", sum(v.numel() * 2 for v in t.values()) / 2**30, "GiB")
