#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""lr339.py NAME --lr X [--lc] --card N (w339, diagnostic 6: the user's LR sweep) -- rerun w326 pass1's ROUND 2 exactly (same 8 tensors, same input level = round 1's re-encoded
level, same rows 2e6 / seed 1001 / warmup 8 / cosine / clip-gnorm 3 / clip-doc 3 / V 12 / host offload) with peak weight lr X instead of 1e-4 (both --lr and --free-eff-lr = X;
the scales are frozen, so only the freed tensors' lr changes); --lc adds w335's long-chat coverage rows (qad335: /data/q27/w335/lc-train-docs.json x 2 copies, ~4.8 % of rows).
Then re-encode each tensor at its shipped K (requant323, C9 for writers) chained onto round 1's level, and read F-CX A / F-XC A / F2-CX A / F2-XC A / LC-A (ev339).
--max-steps N = a gradient probe (train N steps, no re-encode / read; qad339 logs per-tensor gradient norms). OUT = /data/q27/w339/lr/NAME/{train, rq-TAG, lv<i>, lv}; reads /data/q27/w339/reads/NAME. Restartable: every step is skipped when its output exists."""
import argparse, os, subprocess, sys, time
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue"); import fam323

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--lr", required=True); ap.add_argument("--lc", action="store_true")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--max-steps", default="0")
ap.add_argument("--drop", default=None, help="tags left out of the round (e.g. out0: the 7-tensor variant; --max-steps probes only)")
ap.add_argument("--round", type=int, default=2, choices=(1, 2), help="1 = round 1's tensors / shipped input level / seed 1000 (only for --max-steps gradient probes)")
a = ap.parse_args()
Q = "/data/q27"; IN = f"{Q}/w214"; LV = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"; PY = f"{Q}/venv/bin/python"
W26 = f"{Q}/w326"; LEVEL = f"{W26}/pass1/r01/lv/trunk"; TAGS = ["down8", "down24", "down40", "down56", "out17", "o31", "out48", "out0"]; SEED = 1001
if a.round == 1:
    assert a.max_steps != "0", "--round 1 is for gradient probes only"
    LEVEL = f"{LV}/trunk"; TAGS = ["down0", "down16", "down32", "down48", "out9", "out24", "o39", "out56"]; SEED = 1000
if a.drop:
    assert a.max_steps != "0", "--drop is for probes only"
    TAGS = [t for t in TAGS if t not in a.drop.split(",")]
O = f"{Q}/w339/lr/{a.name}"; os.makedirs(O, exist_ok=True); CK = f"{O}/train/ckpt-2e+06"


def log(s):
    line = time.strftime("%m-%d %H:%M:%S") + " " + s; print(line, flush=True); open(f"{O}/driver.log", "a").write(line + "\n")


def env():
    e = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{W26}/code/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
             PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
             PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    e.pop("HIP_VISIBLE_DEVICES", None); e.pop("CUDA_VISIBLE_DEVICES", None); return e


def run(cmd, out_log):
    log(">> " + " ".join(cmd)); return subprocess.run(cmd, env=env(), stdout=open(out_log, "a"), stderr=subprocess.STDOUT).returncode


# T: grid326's train() command for round 2 (k = 2), lr changed
OUT = f"{O}/train"; os.makedirs(OUT, exist_ok=True)
if not os.path.exists(f"{CK}/.done") and not os.path.exists(f"{OUT}/MAXSTEPS"):
    c = [PY, f"{Q}/w339/code/qad339.py", OUT, "--model", MODEL, "--level", LEVEL, "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
         "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors",
         "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", "none", "--Q", "1024",
         "--budgets", "2e6", "--V", "12", "--lr", a.lr, "--warmup", "8", "--decay-shape", "cosine-all", "--seed", str(SEED), "--fixed-eval", "20000", "--fe-every", "25",
         "--save-every", "40", "--clip-gnorm", "3", "--clip-doc", "3", "--free-key", ",".join(fam323.keys(TAGS)), "--free-eff-lr", a.lr,
         "--train-tensors", fam323.regex(TAGS), "--free-offload", "host"]
    if a.lc: c += ["--lc-docs", f"{Q}/w335/lc-train-docs.json", "--lc-copies", "2"]
    if a.max_steps != "0": c += ["--max-steps", a.max_steps]
    t0 = time.time(); rc = run(c, f"{OUT}/stdout.log"); assert rc == 0, f"trainer failed rc={rc}: {OUT}/stdout.log"
    if a.max_steps != "0": open(f"{OUT}/MAXSTEPS", "w").close(); log(f"--max-steps {a.max_steps} done (smoke)"); sys.exit(0)
    assert os.path.exists(f"{CK}/.done"), CK; log(f"trained in {time.time() - t0:.0f} s")
if a.max_steps != "0": sys.exit(0)
# R: chained re-encode onto round 1's level
prev = LEVEL
for i, t in enumerate(TAGS):
    out = f"{O}/lv/trunk" if i == len(TAGS) - 1 else f"{O}/lv{i}/trunk"; wk = f"{O}/rq-{t}"
    if not os.path.exists(f"{wk}/DONE"):
        os.makedirs(wk, exist_ok=True)
        rc = run([PY, f"{W26}/code/experiments/323-break-queue/requant323.py", t, "--size", "2.50", "--level-in", prev, "--level-out", out, "--work", wk,
                  "--params", f"{CK}/params.pt", "--card", a.card], f"{wk}/stdout.log")
        assert rc == 0 and os.path.exists(f"{wk}/DONE"), f"requant {t} failed: {wk}/stdout.log"
    prev = out
# E: reads (half A only)
rc = run([PY, f"{Q}/w339/code/ev339.py", a.name, "--level", prev, "--sets", "cxA,xcA,f2cxA,f2xcA,lcA", "--card", a.card], f"{O}/read.log")
assert rc == 0, f"read failed: {O}/read.log"
log(f"LR339 DONE {a.name}")
