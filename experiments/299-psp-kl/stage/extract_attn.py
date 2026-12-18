#!/usr/bin/env python3
"""extract_attn.py CKPT OUT_DIR -- the 27B's 64 attention weights (layers.N.self_attn.{q,k,v,o}_proj.weight, language_model only) into one model.safetensors
(rxq.quant.Ckpt reads a single file without an index). Runs on box2 (reads the bf16 checkpoint)."""
import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file
ck, out = sys.argv[1], sys.argv[2]
wm = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
keys = sorted(k for k in wm if k.startswith("model.language_model.layers.") and ".self_attn." in k and k.endswith("_proj.weight"))
assert len(keys) == 64, len(keys)
t = {}
for k in keys:
    with safe_open(f"{ck}/{wm[k]}", "pt", device="cpu") as f: t[k] = f.get_tensor(k)
os.makedirs(out, exist_ok=True)
save_file(t, f"{out}/model.safetensors.part", metadata={"format": "pt"}); os.replace(f"{out}/model.safetensors.part", f"{out}/model.safetensors")
print("wrote", len(keys), sum(v.numel() * 2 for v in t.values()) / 2**30, "GiB")
