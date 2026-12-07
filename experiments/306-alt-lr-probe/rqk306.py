#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""rqk306.py ARM --K K [--rows 1e7] --card N (lead 12-07, from rq306.py: K sweep of the requant; ARM "orig" = the original weight, no params)

rq306.py ARM [--rows 2e6] --card N (w306) -- re-encode the arm's freed L44 down tensor (final checkpoint, ARM's `ckpt-<rows>/params.pt`) with the production
quantizer (requant306.py = w298's requant298: v3.toml, level H_in / H_out, the tensor's own K), swap it into a copy of the 2.50 level and read the whole
j217 with the trainer's forward (qad306 --eval-only, the level only: the probe trained no scales). Output RUN/rq/result.json, RUN/rq-eval/eval.json. Restartable (DONE markers)."""
import argparse, json, os, subprocess, sys, time

ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--rows", default="1e7"); ap.add_argument("--K", type=float, required=True); ap.add_argument("--layer", type=int, default=44)
ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--runs", default="/data/q27/w306/runs")
ap.add_argument("--golden", default="/data/q27/w217/slices/golden-j217")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w306"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LEVEL0 = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
RUN = f"{a.runs}/{a.arm}"; OUT = f"{a.runs}/ksweep/{a.arm}-K{a.K:g}"; os.makedirs(OUT, exist_ok=True); KEY = f"model.language_model.layers.{a.layer}.mlp.down_proj"
ck = None if a.arm == "orig" else f"{RUN}/ckpt-{float(a.rows):.0e}"
if ck: assert os.path.exists(f"{ck}/.done"), f"{ck} not finished"
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
ENV["RQ_ALLOW_K_CHANGE"] = "1"; ENV.pop("HIP_VISIBLE_DEVICES", None); ENV.pop("CUDA_VISIBLE_DEVICES", None)
PY = f"{Q}/venv/bin/python"


def run(cmd, log):
    print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), env=ENV, stdout=open(log, "a"), stderr=subprocess.STDOUT); assert r.returncode == 0, f"failed rc={r.returncode}: {log}"


lv = f"{OUT}/lv"; rq = f"{OUT}/rq"
if not os.path.exists(f"{rq}/DONE"):
    os.makedirs(lv, exist_ok=True)
    run([PY, f"{CODE}/experiments/306-alt-lr-probe/requant306.py", "--key", KEY, "--level-in", f"{LEVEL0}/trunk", "--level-out", f"{lv}/trunk", "--work", rq,
         *(["--params", f"{ck}/params.pt"] if ck else []), "--K", a.K, "--card", a.card], f"{OUT}/rq.log")
mp = f"{lv}/map214.json"
if not os.path.exists(mp):                      # the map's per-weight rate follows the new K (a copy; the level's own map is untouched)
    m = json.load(open(f"{LEVEL0}/map214.json"))
    for w in m["weights"].values():
        if KEY in w.get("keys", []): w["rate"] = a.K
    json.dump(m, open(mp + ".part", "w"), indent=1); os.replace(mp + ".part", mp)
for f in ("head", "R16.npy", "ab.safetensors"):
    d = f"{lv}/{f}"
    if not os.path.lexists(d): os.symlink(os.path.realpath(f"{LEVEL0}/{f}"), d)
print("requant:", open(f"{rq}/result.json").read(), flush=True)
ev = f"{OUT}/eval"
if not os.path.exists(f"{ev}/DONE"):
    os.makedirs(ev, exist_ok=True)
    run([PY, f"{CODE}/experiments/306-alt-lr-probe/qad306.py", ev, "--model", MODEL, "--level", f"{lv}/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
         "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LEVEL0}/head", "--head-perm", f"{LEVEL0}/R16.npy",
         "--ab", f"{LEVEL0}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", "none",
         "--eval-only", a.golden, "--Q", "1024"], f"{ev}/stdout.log")
    open(f"{ev}/DONE", "w").close()
e = json.load(open(f"{ev}/eval.json")); print("RQK306", a.arm, a.K, "j217 KL/row after the re-encode:", e["kl_row"], "rows", e["rows"], flush=True)
