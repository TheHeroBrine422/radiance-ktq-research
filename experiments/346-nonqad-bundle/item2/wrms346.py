#!/usr/bin/env python3
"""wrms346.py (colo) -- per-expert RMS of the gate_up / down weights of layers 0-3 of Qwen3.5-35B-A3B (the second sensitivity definition of item 2a: input energy x weight RMS^2)."""
import json, numpy as np, torch
from safetensors import safe_open
D = "/data/work/w346/qwen35moe"; idx = json.load(open(f"{D}/index.json")); out = {"gu": [], "dn": []}
for l in range(4):
    for nm, key in (("gu", f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"), ("dn", f"model.language_model.layers.{l}.mlp.experts.down_proj")):
        with safe_open(f"{D}/{idx[key]}", "pt") as f: w = f.get_tensor(key).float()
        out[nm].append(w.pow(2).mean(dim=(1, 2)).sqrt().numpy())
np.savez("/data/work/w346/wrms-L4.npz", gu=np.array(out["gu"]), dn=np.array(out["dn"])); print("ok", np.array(out["gu"]).shape)
