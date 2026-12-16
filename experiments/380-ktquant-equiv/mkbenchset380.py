#!/usr/bin/env python3
"""mkbenchset380.py OUT.json -- bench-set.json (versioned): tensors380.txt's 13 linears with family, Hessian name + sha256 of the Hessian file, H_out file + sha256, K set, seeds, settings.
Run on box2 (the files live there)."""
import hashlib, json, os, sys
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
from rxq import qwen35, config as C
HERE = os.path.dirname(os.path.abspath(__file__)); HESS = "/data/q27/challenge/hessians/calib"; HOUT = "/data/q27/w210/hout/bn1920"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
cfg = C.load(None); shas = {}; out = []
for l in open(f"{HERE}/tensors380.txt"):
    if l.startswith("#") or not l.strip(): continue
    tag, key, sk = l.split(); sk = float(sk)
    lay, gi, j, hname, _ = qwen35.locate(key); seed, seed_first = qwen35.seed(key, 0); fam = qwen35.family(key)
    for p in (f"{HESS}/{hname}.safetensors", f"{HOUT}/{key}.safetensors"):
        if p not in shas: shas[p] = sha(p)
    Ks = []
    for v in (sk, 2.0, 3.375, 4.0):
        if v not in Ks: Ks.append(v)
    out.append({"tag": tag, "key": key, "layer": lay, "family": fam, "shipped_K": sk, "K": Ks, "hname": hname, "hessian": f"{HESS}/{hname}.safetensors", "hessian_sha256": shas[f"{HESS}/{hname}.safetensors"],
                "hout": f"{HOUT}/{key}.safetensors", "hout_sha256": shas[f"{HOUT}/{key}.safetensors"], "seed_offset": 0, "seed": seed, "sign_head_seed": seed_first,
                "sigma_reg": 0.005 if fam in ("attn_qg", "attn_k", "attn_v", "ssm_qkv", "ssm_z") else 0.025, "tile_cd": fam == "attn_qg", "block_order_applies": fam in qwen35.READERS})
json.dump({"version": 1, "name": "w380 encoder benchmark set", "checkpoint": "/data/q27/models/qwen38-27b-bf16 (Qwen3.8-27B bf16)", "settings_stamp": C.settings_stamp(cfg),
           "settings": "pipeline/config/v3.toml at main c0414f80: scaled Hessian, sigma_reg 0.025 (0.005 layer-input group), sigma_reg_out 0.01, H_out bn1920 blocks, tile CD 3 on attn_qg, measured drift, clamp, refit hout, #117 block order (readers), C9 not in the metrics",
           "tensors": out}, open(sys.argv[1], "w"), indent=1)
print(len(out), "tensors", len(shas), "files hashed")
