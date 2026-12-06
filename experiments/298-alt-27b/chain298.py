#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""chain298.py LANE --mode alt|ctl|zero|base (w298) -- one restartable lane of the 27B free-then-requant transfer test; box2, run under the card's flock.

  alt   per tensor (MLP-down of --layers, in order): qad298 trains [tensor freed from its ORIGINAL weight (fp32 master, Adam at --free-eff-lr) + the
        scales of layers --train-layers] for --rows gen rows -> requant298 (production quantizer, level H_in / H_out, tensor's own K) -> the level with the
        tensor swapped; the scales carry on (fresh Adam), the tensor's own scales restart at 0 (its new record's).
  ctl   the same segments (same data seeds / order, same lr, same rows) with nothing freed: scales only. Level unchanged.
  zero  requant of the ORIGINAL weights of the same tensors (no training), scales = the release's.
  base  the unchanged release.
Every lane ends with qad298 --eval-only on the held-out golden (per-document KL sums of the gen rows). Markers: RUN/seg-i/DONE, RUN/rq-i/DONE, RUN/eval/DONE."""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("lane")
ap.add_argument("--mode", choices=("alt", "ctl", "zero", "base"), required=True)
ap.add_argument("--layers", default="40-47"); ap.add_argument("--rows", default="7e5")
ap.add_argument("--lr", default="1e-4"); ap.add_argument("--free-eff-lr", default="2e-4"); ap.add_argument("--train-layers", default="40-63")
ap.add_argument("--V", default="12"); ap.add_argument("--seed0", type=int, default=1000); ap.add_argument("--fe-every", default="25")
ap.add_argument("--card", default="0"); ap.add_argument("--runs", default="/data/q27/w298/runs")
ap.add_argument("--snap-at", default="1.5e5,3e5,4e5,5e5,6e5", help="undecayed snapshots of each segment (candidates of the early stop, with the final decayed checkpoint)")
ap.add_argument("--eval-suffix", default="", help="partial-chain read: --layers A-B shorter than the lane's, finished segments are skipped, the eval goes to RUN/eval<suffix>")
ap.add_argument("--max-steps", default="0", help="smoke tests: stop each segment after N optimizer steps")
ap.add_argument("--eval-golden", default="/data/q27/w217/slices/golden-j217"); ap.add_argument("--extra", default="", help="extra trainer flags")
a = ap.parse_args()
Q = "/data/q27"; W = f"{Q}/w298"; CODE = f"{W}/code"; IN = f"{Q}/w214"; LEVEL0 = f"{IN}/lv/2.50"; MODEL = f"{Q}/models/qwen38-27b-bf16"
RUN = f"{a.runs}/{a.lane}"; os.makedirs(RUN, exist_ok=True)
lo, hi = [int(x) for x in a.layers.split("-")]; LAYERS = list(range(lo, hi + 1))
KEY = lambda l: f"model.language_model.layers.{l}.mlp.down_proj"
ENV = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
           PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
           PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
PY = f"{Q}/venv/bin/python"; TRAINER = f"{CODE}/experiments/298-alt-27b/qad298.py"
LOG = open(f"{RUN}/chain.log", "a")


def say(s):
    line = time.strftime("%m-%d %H:%M:%S ") + s; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run(cmd, log, env=ENV):
    say(">> " + " ".join(map(str, cmd)) + f"  (log {log})")
    with open(log, "a") as fh: r = subprocess.run(list(map(str, cmd)), env=env, stdout=fh, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f"failed rc={r.returncode}: {log}"


def common(out, level, snap="none"):
    return [PY, TRAINER, out, "--model", MODEL, "--level", f"{level}/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
            "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LEVEL0}/head", "--head-perm", f"{LEVEL0}/R16.npy",
            "--ab", f"{LEVEL0}/ab.safetensors", "--build-lock", f"{W}/build.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", snap]


def best_ckpt(out, final):
    """the 0.8B recipe's early stop: of the segment's checkpoints (undecayed snapshots + the final decayed one) the one with the lowest fixed-eval KL (22 held-out calib qad docs, 21 k rows; not the judge)"""
    rows = [json.loads(l) for l in open(f"{out}/fixed.jsonl")]
    c = sorted((x["kl"], x["what"]) for x in rows if x["what"].startswith("ckpt "))
    kl, what = c[0]; name = f"{out}/ckpt-" + what.split(" ", 1)[1]
    assert os.path.exists(f"{name}/.done"), name
    say(f"{os.path.basename(out)} early stop: " + ", ".join(f"{w.split(' ', 1)[1]} {k:.5f}" for k, w in sorted(c, key=lambda t: t[1])) + f" -> {os.path.basename(name)}")
    return name


def level_dir(i):          # i = number of requants applied (0 = the release); a level dir holding trunk/ (symlinked files)
    return LEVEL0 if i == 0 else f"{RUN}/lv-{i:02d}"


def final_level(): return level_dir(len(LAYERS)) if a.mode in ("alt", "zero") else LEVEL0


def strip_carry(params, dst):
    """the checkpoint's scales without the freed master weight (':m'): next stage's --init / the eval's --init (which refuses parameters the student lacks)"""
    import torch
    sys.path.insert(0, f"{CODE}/tools/qad/qad220")     # params.pt pickles qad220.BK (the budget key)
    import qad220  # noqa: F401
    if not os.path.exists(dst):
        z = torch.load(params, weights_only=False, map_location="cpu")
        z["state"] = {k: v for k, v in z["state"].items() if not k.endswith(":m")}
        torch.save(z, dst + ".part"); os.replace(dst + ".part", dst)
    return dst


carry = None
nseg = len(LAYERS)
if a.mode in ("alt", "ctl"):
    R = a.rows; Rn = float(R)
    for i, l in enumerate(LAYERS):
        out = f"{RUN}/seg-{i}"
        ck = f"{out}/ckpt-{Rn:.0e}"
        lv_in = level_dir(i) if a.mode == "alt" else LEVEL0
        if not os.path.exists(f"{ck}/.done"):
            cmd = common(out, lv_in, a.snap_at) + ["--budgets", R, "--V", a.V, "--Q", "1024", "--lr", a.lr, "--train-layers", a.train_layers, "--seed", a.seed0 + i,
                                        "--fixed-eval", "20000", "--fe-every", a.fe_every, "--save-every", "40"]
            if a.max_steps != "0": cmd += ["--max-steps", a.max_steps]
            if carry: cmd += ["--init", carry]
            if a.mode == "alt": cmd += ["--free-key", KEY(l), "--free-eff-lr", a.free_eff_lr]
            cmd += a.extra.split()
            os.makedirs(out, exist_ok=True)
            run(cmd, f"{out}/stdout.log")
        assert os.path.exists(f"{ck}/.done") or a.max_steps != "0", ck
        if a.max_steps != "0" and not os.path.exists(f"{ck}/.done"): say("smoke: no checkpoint at --max-steps (stopped early), chain ends"); sys.exit(0)
        ck = best_ckpt(out, ck)
        carry = strip_carry(f"{ck}/params.pt", f"{out}/carry.pt")
        if a.mode == "alt":
            rq = f"{RUN}/rq-{i}"
            if not os.path.exists(f"{rq}/DONE"):
                os.makedirs(f"{RUN}/lv-{i + 1:02d}", exist_ok=True)
                run([PY, f"{CODE}/experiments/298-alt-27b/requant298.py", "--key", KEY(l), "--level-in", f"{lv_in}/trunk", "--level-out", f"{RUN}/lv-{i + 1:02d}/trunk",
                     "--work", rq, "--params", f"{ck}/params.pt", "--card", a.card], f"{rq}.log")
            for f in ("head", "R16.npy", "ab.safetensors", "map214.json"):
                d = f"{RUN}/lv-{i + 1:02d}/{f}"
                if not os.path.lexists(d): os.symlink(os.path.realpath(f"{LEVEL0}/{f}"), d)
            say(f"requant {i} (layer {l}): " + open(f"{rq}/result.json").read())
elif a.mode == "zero":
    for i, l in enumerate(LAYERS):
        rq = f"{RUN}/rq-{i}"
        lv_in = level_dir(i)
        if not os.path.exists(f"{rq}/DONE"):
            os.makedirs(f"{RUN}/lv-{i + 1:02d}", exist_ok=True)
            run([PY, f"{CODE}/experiments/298-alt-27b/requant298.py", "--key", KEY(l), "--level-in", f"{lv_in}/trunk", "--level-out", f"{RUN}/lv-{i + 1:02d}/trunk",
                 "--work", rq, "--card", a.card], f"{rq}.log")
        for f in ("head", "R16.npy", "ab.safetensors", "map214.json"):
            d = f"{RUN}/lv-{i + 1:02d}/{f}"
            if not os.path.lexists(d): os.symlink(os.path.realpath(f"{LEVEL0}/{f}"), d)
        say(f"requant {i} (layer {l}): " + open(f"{rq}/result.json").read())

ev = f"{RUN}/eval{a.eval_suffix}"
if not os.path.exists(f"{ev}/DONE"):
    os.makedirs(ev, exist_ok=True)
    cmd = common(ev, final_level()) + ["--eval-only", a.eval_golden, "--Q", "1024"]
    if carry: cmd += ["--init", carry]
    run(cmd, f"{ev}/stdout.log")
    open(f"{ev}/DONE", "w").close()
say(f"LANE {a.lane} DONE: " + str({k: v for k, v in json.load(open(f"{ev}/eval.json")).items() if k != "docs"}))
