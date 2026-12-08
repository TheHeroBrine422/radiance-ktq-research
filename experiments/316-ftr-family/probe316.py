#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""probe316.py TAG [--rows 2e6] [--free-lr 1e-4] [--clip-doc 3] --card N (w316) -- one FTR family arm (fam316.py: q11, o43, gu12, ..): free the arm's tensor(s) of the shipped 2.50 level
from the ORIGINAL weight, train ONLY those weights (Adam at the absolute weight lr, peak; warmup 8 + cosine to 0; clip-gnorm 3; --clip-doc 3) on w306's 2 M-row plan (w214 plan, seed 1000, V 12 x Q 1024,
qad + fit pools; never verify / the fresh pools), scales and every other tensor frozen at the shipped codes. No judge reads here (the fresh pools are read after the re-encode by ev316.py);
the calib fixed-eval (21 k rows) is read every 25 steps (OUT/fixed.jsonl). Restartable: the trainer resumes from OUT/state.pt, a finished arm is skipped (OUT/ckpt-<rows>/.done). Run under the card's flock (sched316.py does)."""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fam316

ap = argparse.ArgumentParser(); ap.add_argument("tag")
ap.add_argument("--free-lr", default="1e-4"); ap.add_argument("--rows", default="2e6"); ap.add_argument("--clip-doc", default="3")
ap.add_argument("--V", default="12"); ap.add_argument("--seed", default="1000"); ap.add_argument("--warmup", default="8"); ap.add_argument("--clip", default="3")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--runs", default="/data/q27/w316/runs")
ap.add_argument("--max-steps", default="0", help="smoke tests"); ap.add_argument("--extra", default="")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w316"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LEVEL0 = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
arm = fam316.arm(a.tag); OUT = f"{a.runs}/{a.tag}"; os.makedirs(OUT, exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)      # ROCR_VISIBLE_DEVICES alone picks the card (w298: both set = indexed twice)
ck = f"{OUT}/ckpt-{float(a.rows):.0e}"
if os.path.exists(f"{ck}/.done"): print("arm done already", ck); sys.exit(0)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/316-ftr-family/qad316.py", OUT, "--model", MODEL, "--level", f"{LEVEL0}/trunk", "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LEVEL0}/head",
       "--head-perm", f"{LEVEL0}/R16.npy", "--ab", f"{LEVEL0}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew",
       "--a8-int8", "--snap-at", "none", "--budgets", a.rows, "--V", a.V, "--Q", "1024", "--lr", "1e-4", "--warmup", a.warmup, "--decay-shape", "cosine-all",
       "--seed", a.seed, "--fixed-eval", "20000", "--fe-every", "25", "--save-every", "40", "--clip-gnorm", a.clip, "--clip-doc", a.clip_doc,
       "--free-key", ",".join(arm["keys"]), "--free-eff-lr", a.free_lr, "--train-tensors", arm["train_regex"]]
if a.max_steps != "0": cmd += ["--max-steps", a.max_steps]
cmd += a.extra.split()
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"trainer failed rc={r.returncode}: {OUT}/stdout.log"
if a.max_steps == "0": assert os.path.exists(f"{ck}/.done"), ck
print(time.strftime("%m-%d %H:%M:%S"), "ARM DONE", a.tag, flush=True)
