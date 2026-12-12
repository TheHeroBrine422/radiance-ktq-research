#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run350.py NAME [--measure-from STATE] [--max-steps N] [--dry] (w350, INDEX #338) -- one sketch measurement run on two cards (through pair343.sh:
ROCR_VISIBLE_DEVICES = both cards). The trainer command is w347's BN2-v11 command exactly (/data/q27/w347/runs/BN2-v11/run343.json: V1.1 2.50 start, FV's
plan / data / order (plan-r01, seed 1001), window Q 8192 with state carried, cap 262144, the 4 FTR tensors down4 / o19 / out36 / down52, --measure-only,
200 steps) with: the script -> qad350.py (this code copy), OUT -> /data/q27/w350/runs/NAME, --save-every 100000 (no state.pt: measure-only never resumes;
numerics unchanged), + --sketch-m / --sketch-seed, + --measure-from STATE if given, --level LEVEL replaces the start level if given.
Restart: a run dir without MAXSTEPS from an earlier attempt is moved to NAME.partK (its sketches stay readable) and the run starts fresh.
--take-pair (lead 12-12: this run goes ahead of every waiting line, incl. the W349 pair jobs already waiting inside pair343.sh): instead of pair343.sh, poll the
four card locks every 0.5 s and take two only when two are free at once (a single free card is released again at once, so no half-held pair can block
another pair job); the locks are held by this process while the trainer runs. pair343's waiting jobs poll every 15-20 s, so a pair that frees goes here.
Start / end lines -> /data/q27/w347/screens.log (US Central)."""
import argparse, fcntl, json, os, subprocess, sys, time

Q = "/data/q27"; W = f"{Q}/w350"; CODE = f"{W}/code"; IN = f"{Q}/w214"; REF = f"{Q}/w347/runs/BN2-v11/run343.json"; SCREENS = f"{Q}/w347/screens.log"
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--measure-from", default=None); ap.add_argument("--max-steps", default="200")
ap.add_argument("--level", default=None, help="lead 12-12: another start level's trunk (e.g. the shipped /data/q27/w214/lv/2.50/trunk); default BN2-v11's V1.1 2.50")
ap.add_argument("--sketch-m", default="131072"); ap.add_argument("--sketch-seed", default="350"); ap.add_argument("--dry", action="store_true")
ap.add_argument("--take-pair", action="store_true", help="take two free card locks directly (0.5 s poll) instead of running under pair343.sh")
a = ap.parse_args()


def log(s): print(time.strftime("%m-%d %H:%M:%S"), s, flush=True)


def screens_log(msg):
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    with open(SCREENS, "a") as f: f.write(f"{ts} {msg}\n")


def env(cards):                                             # = run347.env
    e = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
             PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=cards,
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
             PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    e.pop("HIP_VISIBLE_DEVICES", None); e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def take_pair():
    """two card locks free at the same moment -> held (the open files stay referenced for the life of this process); returns 'c1,c2' and the files"""
    t0 = time.time()
    while True:
        got = []
        for c in range(4):
            f = open(f"{Q}/locks/card{c}.lock", "a")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); got.append((c, f))
            except OSError: f.close()
            if len(got) == 2:
                log(f"took card{got[0][0]}.lock + card{got[1][0]}.lock after {time.time() - t0:.0f} s"); return f"{got[0][0]},{got[1][0]}", [x for _, x in got]
        for _, f in got: f.close()
        time.sleep(0.5)


def command(OUT):
    c = list(json.loads(open(REF).readline())["cmd"])
    assert c[1].endswith("/qad347.py") and c[2] == f"{Q}/w347/runs/BN2-v11" and "--measure-only" in c, c[:3]
    c[1] = f"{CODE}/experiments/350-bnoise-sketch/qad350.py"; c[2] = OUT
    i = c.index("--save-every"); c[i + 1] = "100000"
    i = c.index("--max-steps"); c[i + 1] = a.max_steps
    if a.level: i = c.index("--level"); c[i + 1] = a.level
    c += ["--sketch-m", a.sketch_m, "--sketch-seed", a.sketch_seed]
    if a.measure_from: c += ["--measure-from", a.measure_from]
    return c


def main():
    OUT = f"{W}/runs/{a.name}"
    if os.path.exists(f"{OUT}/MAXSTEPS"): log(f"{a.name}: measured already"); return 0
    c = command(OUT); cards = os.environ.get("ROCR_VISIBLE_DEVICES", "0")
    if a.dry: print(json.dumps(c)); return 0
    if a.take_pair: cards, held = take_pair()
    if os.path.isdir(OUT) and os.listdir(OUT):
        k = 1
        while os.path.exists(f"{OUT}.part{k}"): k += 1
        os.replace(OUT, f"{OUT}.part{k}"); log(f"{a.name}: earlier attempt moved to {OUT}.part{k}")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"argv": sys.argv, "cmd": c, "cards": cards, "time": time.strftime("%F %T")}, open(f"{OUT}/run350.json", "w"))
    screens_log(f"W350 {a.name} sketch measurement start on cards {cards} (BN2-v11 setup, sketch m {a.sketch_m}" + (f", from {a.measure_from}" if a.measure_from else "")
                + (f", level {a.level}" if a.level else "") + ")")
    t0 = time.time(); log(">> " + " ".join(c))
    rc = subprocess.run(c, env=env(cards), stdout=open(f"{OUT}/stdout.log", "a"), stderr=subprocess.STDOUT).returncode
    screens_log(f"W350 {a.name} ended rc {rc} after {(time.time() - t0) / 3600:.2f} h" + ("" if rc == 0 else f" -- FAILED, see {OUT}/stdout.log"))
    if rc == 0: open(f"{OUT}/MAXSTEPS", "w").close()
    return rc


sys.exit(main())
