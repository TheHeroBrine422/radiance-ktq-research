#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ev335.py (w335 = ev323.py with the long-chat panel sets lcA / lcB = /data/q27/pools335/lc/golden, halves /data/q27/w335/halves/lc{A,B}.json, OUT /data/q27/w335/reads/NAME; every other read path unchanged)
ev323.py NAME [--size 2.50] [--level TRUNK] [--tags T1,.. --init PARAMS.pt] [--bf16-layers SPEC] [--sets cxA,xcA] --card N (w323) -- the w316 read path (qad323 --eval-only,
the trainer's forward: a8-int8, compiled scales) on half A of w314's fresh pools (cxA = F-CX A, xcA = F-XC A, oodA = F-OOD A; half B is never indexed or read):
OUT = /data/q27/w323/reads/NAME/eval-<set>.json (per-document KL sums on the scored gen rows). --level = the trunk read (default: the shipped --size trunk), head / R16 / ab of --size;
--tags + --init = a dense-end read (the freed tensors from a trainer checkpoint); --bf16-layers = the 4c window (frozen bf16 neighbours; not a shipping config). Restartable."""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import fam323

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--size", default="2.50"); ap.add_argument("--level", default=None)
ap.add_argument("--tags", default=None); ap.add_argument("--init", default=None); ap.add_argument("--bf16-layers", default=None); ap.add_argument("--bf16-exclude", default=None, help="tags kept quantized inside the window")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--sets", default="cxA,xcA")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w323"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LV = f"{IN}/lv/{a.size}"; MODEL = f"{Q}/models/qwen38-27b-bf16"
POOLS = {"lcA": f"{Q}/pools335/lc/golden", "lcB": f"{Q}/pools335/lc/golden", "cxA": f"{Q}/pools314/cx/golden", "xcA": f"{Q}/pools314/xc/golden", "oodA": f"{Q}/pools314/ood/golden"}
names = a.sets.split(",")
W35 = f"{Q}/w335"; OUT = f"{W35}/reads/{a.name}"; os.makedirs(OUT, exist_ok=True)
if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): print("read done already", OUT); sys.exit(0)
sets = ",".join(f"{n}={POOLS[n]}@{(W35 if n.startswith('lc') else W)}/halves/{n}.json" for n in names)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/qad323.py", OUT, "--model", MODEL, "--level", a.level or f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head",
       "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
       "--snap-at", "none", "--eval-only", "sets", "--eval-sets", sets, "--Q", "1024"]
if a.init: cmd += ["--free-key", ",".join(fam323.keys(a.tags.split(","), a.size)), "--init", a.init]
if a.bf16_layers: cmd += ["--bf16-layers", a.bf16_layers]
if a.bf16_exclude: cmd += ["--bf16-exclude", ",".join(fam323.keys(a.bf16_exclude.split(","), a.size))]
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"eval failed rc={r.returncode}: {OUT}/stdout.log"
assert all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names), OUT
print("EV323 done", a.name, flush=True)
