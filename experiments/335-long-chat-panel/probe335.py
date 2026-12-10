#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""probe335.py (w335 = probe323.py with qad335.py as the trainer: --extra "--lc-docs FILE --lc-copies N" adds the long-chat coverage rows; OUT = /data/q27/w335/runs/NAME)
probe323.py NAME --tags T1[,T2..] [--size 2.50] [--level TRUNK] [--rows 2e6] [--seed 1000] [--clip-doc 3] [--bf16-layers SPEC] [--extra "..."] --card N (w323)
One FTR training arm = w316's probe316 recipe (free the tags' tensors from the ORIGINAL weight, train only them: Adam at lr 1e-4 absolute, warmup 8 + cosine, clip-gnorm 3,
--clip-doc 3, V 12 x Q 1024, the w214 plan, qad + fit pools) with: several tags at once (joint arm), any base level (a sequential arm trains on the previous step's re-encoded
trunk), the shipped head / R16 / ab of --size, a data-order seed, a row budget, a bf16 window (qad323 --bf16-layers), tail-safe loss options through --extra.
OUT = /data/q27/w323/runs/NAME (ckpt-<rows>/params.pt, grad0.json). OOM: one retry on the lower-memory path (--V 6, fresh state); a second OOM writes OUT/OOM (+ the peak seen)
and exits 0 (the arm's chain is skipped by sched323's @skipif). Restartable (qad220 resumes from OUT/state.pt; a finished arm is skipped)."""
import argparse, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import fam323

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--tags", required=True); ap.add_argument("--size", default="2.50"); ap.add_argument("--level", default=None)
ap.add_argument("--free-lr", default="1e-4"); ap.add_argument("--rows", default="2e6"); ap.add_argument("--clip-doc", default="3"); ap.add_argument("--seed", default="1000")
ap.add_argument("--V", default="12"); ap.add_argument("--bf16-layers", default=None); ap.add_argument("--card", default=os.environ.get("CARD", "0"))
ap.add_argument("--runs", default="/data/q27/w335/runs"); ap.add_argument("--max-steps", default="0"); ap.add_argument("--extra", default="")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w323"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LV = f"{IN}/lv/{a.size}"; MODEL = f"{Q}/models/qwen38-27b-bf16"
tags = a.tags.split(","); OUT = f"{a.runs}/{a.name}"; os.makedirs(OUT, exist_ok=True)
ck = f"{OUT}/ckpt-{float(a.rows):.0e}"
if os.path.exists(f"{ck}/.done"): print("arm done already", ck); sys.exit(0)
if os.path.exists(f"{OUT}/OOM"): print("arm OOM-dropped before", open(f"{OUT}/OOM").read()); sys.exit(0)
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
json.dump({"name": a.name, "tags": tags, "size": a.size, "level": a.level or f"{LV}/trunk", "rows": a.rows, "seed": a.seed, "clip_doc": a.clip_doc, "bf16_layers": a.bf16_layers,
           "extra": a.extra, "keys": fam323.keys(tags, a.size)}, open(f"{OUT}/arm.json", "w"))


def cmd(V):
    c = [f"{Q}/venv/bin/python", f"{Q}/w335/code/qad335.py", OUT, "--model", MODEL, "--level", a.level or f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt",
         "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head",
         "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew",
         "--a8-int8", "--snap-at", "none", "--budgets", a.rows, "--V", V, "--Q", "1024", "--lr", "1e-4", "--warmup", "8", "--decay-shape", "cosine-all",
         "--seed", a.seed, "--fixed-eval", "20000", "--fe-every", "25", "--save-every", "40", "--clip-gnorm", "3", "--clip-doc", a.clip_doc,
         "--free-key", ",".join(fam323.keys(tags, a.size)), "--free-eff-lr", a.free_lr, "--train-tensors", fam323.regex(tags)]
    if a.bf16_layers: c += ["--bf16-layers", a.bf16_layers]
    if a.max_steps != "0": c += ["--max-steps", a.max_steps]
    return c + a.extra.split()


def oom():
    t = open(f"{OUT}/stdout.log", errors="replace").read()[-20000:]
    return bool(re.search(r"OutOfMemoryError|out of memory|HIP out of memory", t))


V = "6" if os.path.exists(f"{OUT}/LOWMEM") else a.V
for attempt in range(2):
    c = cmd(V); print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(c), flush=True)
    r = subprocess.run(c, env=ENV, stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT)
    if r.returncode == 0: break
    if not oom(): sys.exit(f"trainer failed rc={r.returncode}: {OUT}/stdout.log")
    if V != "6":                                                       # the lower-memory path: half the streams a step (V 6), fresh state (a V 12 state.pt does not resume at V 6)
        print("OOM at V", V, "-> retry at V 6", flush=True); open(f"{OUT}/LOWMEM", "w").write("V 6 after an OOM at V 12\n")
        for f in ("state.pt", "items.json", "plan.json"):
            if os.path.exists(f"{OUT}/{f}"): os.remove(f"{OUT}/{f}")
        V = "6"; continue
    open(f"{OUT}/OOM", "w").write(f"OOM at V 12 and V 6 ({time.strftime('%m-%d %H:%M')}); see stdout.log\n"); print("ARM OOM-DROPPED", a.name, flush=True); sys.exit(0)
else: sys.exit("unreachable")
if a.max_steps == "0": assert os.path.exists(f"{ck}/.done"), ck
print(time.strftime("%m-%d %H:%M:%S"), "ARM DONE", a.name, flush=True)
