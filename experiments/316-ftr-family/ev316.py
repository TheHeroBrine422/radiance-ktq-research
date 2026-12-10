#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ev316.py MODE TAG --card N (w316) -- the judge reads of an arm on half A of the fresh pools (F-CX = cxA, F-XC = xcA; half B is never read), one student build, the trainer's own forward
(a8-int8, compiled scales, as w298 / w306): OUT = /data/q27/w316/reads/<TAG>-<MODE>/eval-{cxA,xcA}.json (per-document KL sums on the scored gen rows).
  MODE base   the shipped 2.50 level (TAG = base);
  MODE dense  the shipped level with the arm's freed tensor(s) loaded from RUNS/TAG/ckpt-<rows>/params.pt (the dense end of the training: before the re-encode);
  MODE rq     the re-encoded level RUNS/TAG/lv/trunk (requant316.py; for down44 w306's re-encode of its 2 M-row lr 1e-4 arm).
Restartable (eval-NAME.json files are skipped when present)."""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fam316

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("base", "dense", "rq")); ap.add_argument("tag")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--runs", default="/data/q27/w316/runs"); ap.add_argument("--rows", default="2e6")
ap.add_argument("--sets", default="cxA,xcA")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w316"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LEVEL0 = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
POOLS = {"cxA": ("cx", f"{Q}/pools314/cx/golden"), "xcA": ("xc", f"{Q}/pools314/xc/golden")}
sets = ",".join(f"{n}={POOLS[n][1]}@{W}/halves/{n}.json" for n in a.sets.split(","))
OUT = f"{W}/reads/{a.tag}-{a.mode}"; os.makedirs(OUT, exist_ok=True)
run = fam316.EXISTING.get(a.tag, f"{a.runs}/{a.tag}")
level, extra = f"{LEVEL0}/trunk", []
if a.mode == "dense":
    arm = fam316.arm(a.tag); extra = ["--free-key", ",".join(arm["keys"]), "--init", f"{run}/ckpt-{float(a.rows):.0e}/params.pt"]
elif a.mode == "rq": level = f"{run}/lv/trunk"
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
cmd = [f"{Q}/venv/bin/python", f"{CODE}/experiments/316-ftr-family/qad316.py", OUT, "--model", MODEL, "--level", level, "--chunks", f"@{IN}/chunks214.txt",
       "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LEVEL0}/head",
       "--head-perm", f"{LEVEL0}/R16.npy", "--ab", f"{LEVEL0}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
       "--snap-at", "none", "--eval-only", "sets", "--eval-sets", sets, "--Q", "1024"] + extra
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"eval failed rc={r.returncode}: {OUT}/stdout.log"
assert all(os.path.exists(f"{OUT}/eval-{n}.json") for n in a.sets.split(",")), OUT
print("EV316 done", a.mode, a.tag, flush=True)
