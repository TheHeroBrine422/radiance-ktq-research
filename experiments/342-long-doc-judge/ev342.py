#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ev342.py (w342 = ev323.py / ev338.py on LD) NAME [--size 2.50] [--level TRUNK] [--sets ldA] --card N -- the w316 read path (qad323 --eval-only, the trainer's forward: a8-int8, compiled scales)
on half A of the long-document judge slice (ldA = LD A: golden /data/q27/pools342/ld/golden, list /data/q27/pools342/ldA.json = document indices in the golden's order).
Half B is not indexed here and is never read (only the A sets exist in POOLS). OUT = /data/q27/w342/reads/NAME/eval-<set>.json (per-document KL sums on the scored gen rows). Restartable."""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import fam323

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--size", default="2.50"); ap.add_argument("--level", default=None)
ap.add_argument("--tags", default=None); ap.add_argument("--init", default=None); ap.add_argument("--bf16-layers", default=None); ap.add_argument("--bf16-exclude", default=None, help="tags kept quantized inside the window")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--sets", default="ldA")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w323"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LV = f"{IN}/lv/{a.size}"; MODEL = f"{Q}/models/qwen38-27b-bf16"
POOLS = {"ldA": f"{Q}/pools342/ld/golden", "ldA60": f"{Q}/pools342/ldA60-sub/golden"}       # ldA60 = the first 60,000 tokens of every LD-A document (the trainer read path holds ~70k tokens of KV on one card)
names = a.sets.split(",")
W38 = f"{Q}/w342"; OUT = f"{W38}/reads/{a.name}"; os.makedirs(OUT, exist_ok=True)
if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): print("read done already", OUT); sys.exit(0)
sets = ",".join(f"{n}={POOLS[n]}@{Q}/pools342/{n}.json" for n in names)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/qad323.py", OUT, "--model", MODEL, "--level", a.level or f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head",
       "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
       "--snap-at", "none", "--eval-only", "sets", "--eval-sets", sets, "--Q", "1024", "--attn-gqa"]       # w342: --attn-gqa (sdpa enable_gqa; forward bitwise vs the default) = no 6x repeated K / V: the default path ran out of memory on a 204k-token document (w342 first attempt)
if a.init: cmd += ["--free-key", ",".join(fam323.keys(a.tags.split(","), a.size)), "--init", a.init]
if a.bf16_layers: cmd += ["--bf16-layers", a.bf16_layers]
if a.bf16_exclude: cmd += ["--bf16-exclude", ",".join(fam323.keys(a.bf16_exclude.split(","), a.size))]
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"eval failed rc={r.returncode}: {OUT}/stdout.log"
assert all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names), OUT
print("EV323 done", a.name, flush=True)
