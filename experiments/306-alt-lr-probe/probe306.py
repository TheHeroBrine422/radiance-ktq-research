#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""probe306.py ARM --free-lr LR [--rows 2.5e6] --card N (w306) -- one arm of the 27B free-tensor lr probe: free ONE tensor (MLP-down L44, the 2.50 level)
from its ORIGINAL weight, train ONLY that weight (Adam at the absolute weight lr LR, peak; warmup + cosine to 0; clip-gnorm 3) on fixed data, with judge
reads (qad306 --judge-gold) every 250 k rows. No requant here (see requant306.sh). Restartable: the trainer resumes from OUT/state.pt, a finished arm is skipped
(OUT/ckpt-<rows>/.done). Run under the card's flock (sched.py does)."""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("arm")
ap.add_argument("--free-lr", required=True); ap.add_argument("--rows", default="2.5e6"); ap.add_argument("--layer", type=int, default=44)
ap.add_argument("--V", default="12"); ap.add_argument("--seed", default="1000"); ap.add_argument("--warmup", default="8"); ap.add_argument("--clip", default="3")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--runs", default="/data/q27/w306/runs")
ap.add_argument("--judge-every", default="2.5e5"); ap.add_argument("--judge-gold", default="/data/q27/w217/slices/golden-j217")
ap.add_argument("--max-steps", default="0", help="smoke tests"); ap.add_argument("--extra", default="")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w306"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LEVEL0 = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
OUT = f"{a.runs}/{a.arm}"; os.makedirs(OUT, exist_ok=True)
KEY = f"model.language_model.layers.{a.layer}.mlp.down_proj"
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)      # ROCR_VISIBLE_DEVICES alone picks the card (w298: both set = indexed twice)
ck = f"{OUT}/ckpt-{float(a.rows):.0e}"
if os.path.exists(f"{ck}/.done"): print("arm done already", ck); sys.exit(0)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/306-alt-lr-probe/qad306.py", OUT, "--model", MODEL, "--level", f"{LEVEL0}/trunk", "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LEVEL0}/head",
       "--head-perm", f"{LEVEL0}/R16.npy", "--ab", f"{LEVEL0}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew",
       "--a8-int8", "--snap-at", "none", "--budgets", a.rows, "--V", a.V, "--Q", "1024", "--lr", "1e-4", "--warmup", a.warmup, "--decay-shape", "cosine-all",
       "--seed", a.seed, "--fixed-eval", "20000", "--fe-every", "25", "--save-every", "40", "--clip-gnorm", a.clip,
       "--free-key", KEY, "--free-eff-lr", a.free_lr, "--train-tensors", rf"layers\.{a.layer}\.mlp\.down_proj:m$",
       "--judge-gold", a.judge_gold, "--judge-every", a.judge_every]
if a.max_steps != "0": cmd += ["--max-steps", a.max_steps]
cmd += a.extra.split()
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"trainer failed rc={r.returncode}: {OUT}/stdout.log"
if a.max_steps == "0": assert os.path.exists(f"{ck}/.done"), ck
print(time.strftime("%m-%d %H:%M:%S"), "ARM DONE", a.arm, flush=True)
