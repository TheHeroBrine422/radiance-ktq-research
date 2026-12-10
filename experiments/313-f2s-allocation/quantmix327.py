#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""quantmix327.py KTSV OUTDIR [--first A --last B] [--config TOML] [--seed-offset N] [--card N] (w327, #313) -- w323's quantmix323.py with the per-key K read from
KTSV (key<TAB>K, every trunk key; knap327.py's <variant>_full_K.tsv) instead of the shipped map214.json; nothing else changed: the production quantizer (rxq job, the settings file --config, H_in = calib
Hessians, H_out bn1920 where the settings apply it at that K) on every trunk linear of layers A..B, job outputs t-<key>.safetensors (+ c9-<key> for the writers) in OUTDIR.
--config = v3.toml (refit on, the release) or w309's iii_norefit cfg.toml (the #138 refit step off; P1a (iii)'s switch). Restartable (finished t- files skipped)."""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("ktsv"); ap.add_argument("out"); ap.add_argument("--card", type=int, default=int(os.environ.get("CARD", "0")))
ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16"); ap.add_argument("--hess", default="/data/q27/challenge/hessians/calib")
ap.add_argument("--hout", default="/data/q27/w210/hout/bn1920"); ap.add_argument("--config", default=os.environ.get("RXQ_CONFIG")); ap.add_argument("--seed-offset", type=int, default=0)
ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=63)
a = ap.parse_args()
os.environ.setdefault("RXQ_DIAG", "0")
from rxq import job, qwen35, config as C
cfg = C.load(a.config); st = C.settings_stamp(cfg)
Kof = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(a.ktsv) if l.strip() and not l.startswith("#")}
keys = [k for l in range(a.first, a.last + 1) for _, ks in qwen35.layer_plan(l) for k in ks]
miss = [k for k in keys if k not in Kof]; assert not miss, f"no K in the map for {miss[:3]}"
os.makedirs(a.out, exist_ok=True)
t0 = time.time(); n = 0
for key in keys:
    if os.path.exists(os.path.join(a.out, f"t-{key}.safetensors")): continue
    K = Kof[key]; K = int(K) if K == int(K) else K
    hout = a.hout if C.hout_applies(cfg, K) else None
    spec = {"type": "rxq.quant", "version": 1, "level": f"w327-{os.path.basename(a.ktsv).split('_')[0]}-{st[:8]}", "K": K, "codebook": "mad", "seed_offset": a.seed_offset, "keys": [key], "settings_stamp": st,
            "inputs": {"ckpt": a.model, "hessians": a.hess, "hin": None, "wpre": None, "hout": hout}, "config": a.config}
    t1 = time.time(); job.run_quant(spec, a.out, a.card, cfg=cfg, profile=False); n += 1
    print(f"{time.strftime('%T')} K{K:g} {key} {time.time() - t1:.0f}s ({n} done this run)", flush=True)
print(f"QUANTMIX327 DONE {a.ktsv} {len(keys)} tensors {time.time() - t0:.0f}s", flush=True)
