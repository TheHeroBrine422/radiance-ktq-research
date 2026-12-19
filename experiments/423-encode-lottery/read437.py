#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""read437.py NAME LEVEL_DIR [--sets fit437,held437] [--card N] (w437, INDEX #423, box2) -- full-model KL of a trunk level against the bf16 teacher's calib golden
(`challenge/golden/calib`, its gen mask = scored positions only), on the w437 slices (document index lists, data/encode-lottery/slices).

The read = run343.py read's path unchanged (qad323 --eval-only, one card, bf16 KV, segments of 1,024 tokens carrying the state, int8 A8 compute as shipped;
head = the shipped 2.50 head (K2.75, R16), GDN a / b = the shipped ab.safetensors, embedding = bf16), only the sets differ.
Output /data/q27/w437/reads/NAME/eval-<set>.json (rows, kl_row, per-document kl_sum / rows); a set already read is skipped (qad323's own rule)."""
import argparse, os, subprocess, sys, time

Q = "/data/q27"; W = f"{Q}/w437"; IN = f"{Q}/w214"; LV = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
GOLD = f"{Q}/challenge/golden/calib"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("level"); ap.add_argument("--sets", default="fit437,held437")
    ap.add_argument("--card", default=os.environ.get("CARD", "0"))
    a = ap.parse_args()
    out = f"{W}/reads/{a.name}"; os.makedirs(out, exist_ok=True)
    names = a.sets.split(",")
    if all(os.path.exists(f"{out}/eval-{n}.json") for n in names): print("read done already", out); return 0
    assert os.path.exists(f"{a.level}/level437.json"), f"{a.level}: not a finished w437 level"
    cmd = [f"{Q}/venv/bin/python", f"{Q}/w323/code/experiments/323-break-queue/qad323.py", out, "--model", MODEL, "--level", a.level,
           "--chunks", f"@{IN}/chunks214.txt", "--calib", GOLD, "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask",
           "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0",
           "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", "none", "--Q", "1024",
           "--eval-only", "sets", "--eval-sets", ",".join(f"{n}={GOLD}@{W}/slices/{n}.json" for n in names)]
    env = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{Q}/w343/code/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
               PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=str(a.card),
               PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
               PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"): env.pop(k, None)
    print(time.strftime("%m-%d %H:%M:%S"), ">>", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, env=env, stdout=open(f"{out}/stdout.log", "a"), stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and all(os.path.exists(f"{out}/eval-{n}.json") for n in names)
    print(time.strftime("%m-%d %H:%M:%S"), a.name, "read", "done" if ok else "FAILED", "rc", rc, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
