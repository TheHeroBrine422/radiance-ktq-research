#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ev339.py NAME [--level TRUNK] [--tags T.. --init PARAMS.pt] [--sets cxA,xcA,f2cxA,f2xcA] --card N (w339) -- ev323 / ev338's read path (qad323 --eval-only from w323's deployed
code = the base reads' code; a8-int8, compiled scales, bf16 KV, scored gen rows) over half-A sets only: cxA / xcA (w323 halves), f2cxA / f2xcA (w338's F2 pools, pools314b halves), lcA (w335's LC-A long chats).
OUT = /data/q27/w339/reads/NAME/eval-<set>.json. Restartable (sets already read are skipped by qad323)."""
import argparse, os, subprocess, sys, time
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue"); import fam323

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--level", default=None); ap.add_argument("--tags", default=None); ap.add_argument("--init", default=None)
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--sets", default="cxA,xcA,f2cxA,f2xcA")
ap.add_argument("--extra-set", default=None, help="NAME=GOLDEN@DOCS.json: one more set (e.g. the calib docs of a training step; training data, not a judge)")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w323"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LV = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
SETS = {"cxA": (f"{Q}/pools314/cx/golden", f"{W}/halves/cxA.json"), "xcA": (f"{Q}/pools314/xc/golden", f"{W}/halves/xcA.json"),
        "f2cxA": (f"{Q}/pools338/cx/golden", f"{Q}/pools314b/f2cxA.json"), "f2xcA": (f"{Q}/pools338/xc/golden", f"{Q}/pools314b/f2xcA.json"),
        "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
if a.extra_set:
    n_, _, r_ = a.extra_set.partition("="); g_, _, l_ = r_.partition("@"); SETS[n_] = (g_, l_)
names = a.sets.split(","); OUT = f"{Q}/w339/reads/{a.name}"; os.makedirs(OUT, exist_ok=True)
if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): print("read done already", OUT); sys.exit(0)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/qad323.py", OUT, "--model", MODEL, "--level", a.level or f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head",
       "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
       "--snap-at", "none", "--eval-only", "sets", "--eval-sets", ",".join(f"{n}={SETS[n][0]}@{SETS[n][1]}" for n in names), "--Q", "1024"]
if a.init: cmd += ["--free-key", ",".join(fam323.keys(a.tags.split(","))), "--init", a.init]
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0 and all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names), f"eval failed rc={r.returncode}: {OUT}/stdout.log"
print("EV339 done", a.name, flush=True)
