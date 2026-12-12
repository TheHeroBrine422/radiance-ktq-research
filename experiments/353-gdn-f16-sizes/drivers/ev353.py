#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ev353.py NAME --size 4.00 (w353 copy of w346 ev346.py with the level size selectable; out /data/q27/w353/reads-py/NAME) NAME --emu f32|f16|bf16 [--every N] [--sets cxA,xcA,lcA] [--docs-from FILE] --card N (box2, w346 item 1) -- w323's ev323.py (the trainer's own forward, a8-int8, compiled scales, segments of --Q 1024 carrying the state)
for the SHIPPED 2.50 trunk with the GDN recurrence replaced by stateemu346.py: per-token fused recurrence (FLA) with the state cache rounded to f16 / bf16 every N tokens (default 1) and at every stored segment
state; `f32` = the same per-token kernel with no rounding (control). Half A only (cxA = F-CX A, xcA = F-XC A, lcA = LC-A; the half files of w323 / w335). Out /data/q27/w346/reads-py/NAME/eval-<set>.json."""
import argparse, os, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--size", default="4.00"); ap.add_argument("--emu", required=True); ap.add_argument("--every", default="1"); ap.add_argument("--sets", default="cxA,xcA,lcA")
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--docs-from", default=None, help="smoke: a docs.json of document indices used for every set")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w323"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LV = f"{IN}/lv/{a.size}"; MODEL = f"{Q}/models/qwen38-27b-bf16"; W346 = f"{Q}/w346"; W353 = f"{Q}/w353"
POOLS = {"cxA": (f"{Q}/pools314/cx/golden", f"{W}/halves/cxA.json"), "xcA": (f"{Q}/pools314/xc/golden", f"{W}/halves/xcA.json"), "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
names = a.sets.split(","); OUT = f"{W353}/reads-py/{a.name}"; os.makedirs(OUT, exist_ok=True)
if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): print("read done already", OUT); sys.exit(0)
sets = ",".join(f"{n}={POOLS[n][0]}@{a.docs_from or POOLS[n][1]}" for n in names)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6", PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1",
           ROCR_VISIBLE_DEVICES=a.card, CARD=a.card, PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"], W346_STATE_ROUND=a.emu, W346_ROUND_EVERY=a.every)
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
qad = f"{CODE}/experiments/323-break-queue/qad323.py"
launcher = ("import sys, os, runpy; sys.path.insert(0, '%s'); import stateemu346; stateemu346.install(); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); "
            "runpy.run_path(sys.argv[0], run_name='__main__')") % f"{W346}/code"
cmd = [f"{Q}/venv/bin/python", "-c", launcher, qad, OUT, "--model", MODEL, "--level", f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json",
       "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales",
       "--compile-ew", "--a8-int8", "--snap-at", "none", "--eval-only", "sets", "--eval-sets", sets, "--Q", "1024"]
print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
assert r.returncode == 0, f"eval failed rc={r.returncode}: {OUT}/stdout.log"
assert all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names), OUT
print("EV346 done", a.name, flush=True)
