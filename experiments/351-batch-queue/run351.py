#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run351.py KIND CELL [options] (w351, INDEX #339) -- one queue step of w351's batch queue (RULES.md). OUT under /data/q27/w351 (code copy /data/q27/w351/code).

KIND train CELL      train one cell on a card pair (run through pair343.sh): qad351 (= qad349 + the train-side chat monitor / abort) on P12's testbed (legacy mix, seed
                     1000, window 12,288, sp4 tensors, host offload, split 32), 8 streams in flight rotated, K windows / step, 2.84M gen rows (lead 12-12: the whole
                     legacy mix, one epoch), warmup 5 % of the steps + cosine-all, undecayed snapshots at 0.5 / 1 / 1.4 / 2 / 2.5M rows (ckpt-raw-*), fixed eval + LC-A 4k (report only) + chatmon at step 0 and every
                     snapshot. The cell's spec (K, lr, level, seed, extra) comes from its name (spec()); written to runs/CELL/spec351.json at the first start and
                     asserted on resume. Writes runs/CELL/END351.json {"status": "done" | "aborted"} only when the run really ended (final ckpt-2.84e+06 .done,
                     or ABORT351.json); for an aborted cell also ana/CELL.final (no end read will come). Otherwise rc 1 (the scheduler retries = resume).
KIND requant CELL --ck CK   re-encode the trained tensors of runs/CELL/ckpt-CK (refit off, requant323) into the cell's start level -> lv/CELL-CK/trunk
                     (.done written as a real file: requant323 symlinks the level-in's .done, w349's bug).
KIND read NAME --level DIR   python-path reads (qad323 --eval-only, one card, bf16 KV, scored rows) of --sets -> reads/NAME/eval-<set>.json; rc 1 unless all exist.

Cells: B{1,2,3}{L,M,H} (grid: K from plan.json, lr = 2.5e-5 sqrt(K) x {0.5, 1, 2}), S1 / S2 (seedpick.json's cells at order seed 1001), G4 (best.json's cell +
--doc-weight 0.5), V11h / V11x1 (best.json's cell from the V1.1 2.50 level at lr / 2 and x 1). Events -> /data/q27/w351/events.log (US Central)."""
import argparse, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import fam323                      # noqa: E402

Q = "/data/q27"; W = f"{Q}/w351"; CODE = f"{W}/code"; IN = f"{Q}/w214"; MODEL = f"{Q}/models/qwen38-27b-bf16"; LV = f"{IN}/lv/2.50"
SHIPPED = f"{LV}/trunk"; V11 = f"{Q}/w340/lv/v11-2.50/trunk"
NOREFIT = f"{Q}/w309/L/iii_norefit/cfg.toml"; TAGS = "down4,o19,out36,down52"
ROWS = "2.84e6"; SNAPS = "5e5,1e6,1.4e6,2e6,2.5e6"; LR0 = 2.5e-5   # lead 12-12: one epoch of the legacy mix (2,841,372 rows), no repeats
LCA4K = f"{Q}/pools335/lc/golden@{Q}/w335/halves/lcA.json"; CHATMON = f"{Q}/challenge/golden/calib@{W}/mon/chatmon.json"
SETS = {"f2cxA": (f"{Q}/pools338/cx/golden", f"{Q}/pools314b/f2cxA.json"), "f2xcA": (f"{Q}/pools338/xc/golden", f"{Q}/pools314b/f2xcA.json"),
        "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
if os.path.exists(f"{W}/lcs/READY"):                        # stage 4 self-written LC panel: A half only (RULES.md)
    SETS["lcsA"] = (f"{W}/lcs/golden", f"{W}/lcs/lcsA.json")

ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("train", "requant", "read")); ap.add_argument("cell")
ap.add_argument("--ck", default=None, help="requant: the checkpoint label (raw-1.4e+06 or 2.84e+06)")
ap.add_argument("--level", default=None, help="read: the level dir")
ap.add_argument("--sets", default="f2cxA,f2xcA,lcA"); ap.add_argument("--card", default=os.environ.get("CARD", "0"))
ap.add_argument("--dry", action="store_true", help="train: print the trainer command, parse it with the trainer's parser, exit")
ap.add_argument("--spec-json", default=None, help="train (tests): use this spec instead of resolving the cell's name")
a = ap.parse_args()


def log(s): print(time.strftime("%m-%d %H:%M:%S"), s, flush=True)


def events(msg):
    os.makedirs(W, exist_ok=True)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    with open(f"{W}/events.log", "a") as f: f.write(f"{ts} {msg}\n")


def grid_spec(i, col, K):
    return {"K": int(K), "lr": LR0 * math.sqrt(K) * {"L": 0.5, "M": 1.0, "H": 2.0}[col], "level": SHIPPED, "seed": 1000, "extra": []}


def spec(cell):
    """the cell's training spec from its name and the decision files (RULES.md)"""
    if cell[0] == "B" and len(cell) == 3:
        i, col = int(cell[1]), cell[2]
        K = 1 if i == 1 else json.load(open(f"{W}/plan.json"))["K"][i - 1]
        return grid_spec(i, col, K)
    if cell in ("S1", "S2"):
        src = json.load(open(f"{W}/seedpick.json"))["cells"][int(cell[1]) - 1]
        s = dict(json.load(open(f"{W}/runs/{src}/spec351.json"))); s["seed"] = 1001; s["twin"] = src; return s
    if cell in ("G4", "V11h", "V11x1"):
        b = json.load(open(f"{W}/best.json"))["best_end"]
        s = dict(json.load(open(f"{W}/runs/{b}/spec351.json"))); s["from"] = b; s["extra"] = list(s.get("extra", []))
        if cell == "G4": s["extra"] += ["--doc-weight", "0.5"]
        else: s["level"] = V11; s["lr"] = s["lr"] / 2 if cell == "V11h" else s["lr"]
        return s
    raise SystemExit(f"unknown cell {cell}")


def env(cards):
    e = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
             PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=cards,
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
             PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    e.pop("HIP_VISIBLE_DEVICES", None); e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def run(cmd, out_log, cards):
    log(">> " + " ".join(cmd))
    return subprocess.run(cmd, env=env(cards), stdout=open(out_log, "a"), stderr=subprocess.STDOUT).returncode


def common(script, out, level, Qlen):
    return [f"{Q}/venv/bin/python", script, out, "--model", MODEL, "--level", level, "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
            "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy",
            "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--Q", Qlen]


def trainer_cmd(OUT, s):
    tags = TAGS.split(",")
    for t in tags: fam323.check(t)
    lr = f"{s['lr']:.6g}"
    c = common(f"{CODE}/experiments/351-batch-queue/qad351.py", OUT, s["level"], "12288")
    c += ["--snap-at", SNAPS, "--exact-ckpt-names", "--budgets", ROWS, "--V", "1", "--seed", str(s["seed"]), "--fe-every", "1000000", "--save-every", "40", "--fixed-eval", "20000",
          "--lr", lr, "--warmup-frac", "1/20", "--decay-shape", "cosine-all", "--clip-gnorm", "3", "--clip-doc", "3",
          "--free-key", ",".join(fam323.keys(tags, "2.50")), "--free-eff-lr", lr, "--train-tensors", fam323.regex(tags), "--free-offload", "host",
          "--cap", "262144", "--split-layers", "32", "--attn-gqa", "--state-card-gb", "1",
          "--streams-in-flight", "8", "--rotate", "--windows-per-step", str(s["K"]), "--monitor2", f"lcA4k={LCA4K}", "--monitor-chat", f"chatmon={CHATMON}"]
    return c + list(s.get("extra", []))


def train():
    OUT = f"{W}/runs/{a.cell}"; os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{OUT}/END351.json"): log(f"{a.cell}: ended already"); return 0
    sp = f"{OUT}/spec351.json"
    s = json.load(open(a.spec_json)) if a.spec_json else spec(a.cell)
    if os.path.exists(sp):
        old = json.load(open(sp)); assert old == s, f"{a.cell}: spec changed since the first start: {old} -> {s}"
    else: json.dump(s, open(sp, "w"))
    cards = os.environ.get("ROCR_VISIBLE_DEVICES", a.card); c = trainer_cmd(OUT, s)
    if a.dry:
        code = ("import sys, json, importlib.util; sp = importlib.util.spec_from_file_location('t351', sys.argv[1]); m = importlib.util.module_from_spec(sp); "
                "sys.argv = sys.argv[1:2]; sp.loader.exec_module(m); z = m.Q.parser().parse_args(json.loads(sys.stdin.read())); "
                "print('parsed:', {k: getattr(z, k, None) for k in ('lr', 'warmup_frac', 'decay_shape', 'budgets', 'snap_at', 'streams_in_flight', 'windows_per_step', "
                "'rotate', 'seed', 'level', 'monitor2', 'monitor_chat', 'abort_ratio', 'abort_consec', 'fe_every', 'doc_weight', 'free_eff_lr', 'Q', 'V', 'cap')})")
        print(json.dumps(c)); r = subprocess.run([c[0], "-c", code, c[1]], input=json.dumps(c[2:]), env=env(cards), capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:]); return r.returncode
    if os.path.exists(f"{OUT}/STOP") and not os.path.exists(f"{OUT}/ABORT351.json"):
        os.rename(f"{OUT}/STOP", f"{OUT}/STOP.{int(time.time())}"); log("removed a non-abort STOP (mem floor / manual) before resuming")
    with open(f"{OUT}/run351.json", "a") as f: f.write(json.dumps({"argv": sys.argv, "cmd": c, "cards": cards, "spec": s, "time": time.strftime("%F %T")}) + "\n")
    events(f"{a.cell} trainer start on cards {cards} (K {s['K']}, lr {s['lr']:.3g}, seed {s['seed']}, level {'V1.1' if s['level'] == V11 else 'shipped'}"
           + (f", {' '.join(s['extra'])}" if s.get("extra") else "") + ")")
    t0 = time.time(); rc = run(c, f"{OUT}/stdout.log", cards); h = (time.time() - t0) / 3600
    if os.path.exists(f"{OUT}/ckpt-2.84e+06/.done"):
        json.dump({"status": "done", "rc": rc}, open(f"{OUT}/END351.json", "w")); events(f"{a.cell} trainer DONE (2.84M rows = one epoch) after {h:.2f} h"); return 0
    if os.path.exists(f"{OUT}/ABORT351.json"):
        z = json.load(open(f"{OUT}/ABORT351.json"))
        json.dump({"status": "aborted", "rc": rc, "abort": z}, open(f"{OUT}/END351.json", "w"))
        os.makedirs(f"{W}/ana", exist_ok=True); open(f"{W}/ana/{a.cell}.final", "w").write("aborted\n")
        events(f"{a.cell} trainer ABORTED by the chat monitor at step {z['step']} (ratios vs step 0: "
               + ", ".join(f"{st}: x{r:.2f}" for st, r in z["ratios"]) + f") after {h:.2f} h"); return 0
    events(f"{a.cell} trainer ended rc {rc} after {h:.2f} h WITHOUT its final checkpoint -- FAILED this attempt (the scheduler retries = resume), see {OUT}/stdout.log")
    return 1


def requant():
    R = f"{W}/runs/{a.cell}"; params = f"{R}/ckpt-{a.ck}/params.pt"
    if not os.path.exists(params): log(f"missing {params}"); return 1
    s = json.load(open(f"{R}/spec351.json")); prev = s["level"]; tags = TAGS.split(","); L = f"{W}/lv/{a.cell}-{a.ck}"
    if os.path.exists(f"{L}/trunk/.done") and not os.path.islink(f"{L}/trunk/.done"): log("re-encoded already"); return 0
    for i, t in enumerate(tags):
        out = f"{L}/trunk" if i == len(tags) - 1 else f"{L}/lv{i}/trunk"; wk = f"{L}/rq-{t}"
        if not os.path.exists(f"{wk}/DONE"):
            os.makedirs(wk, exist_ok=True)
            c = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/requant323.py", t, "--size", "2.50", "--level-in", prev, "--level-out", out, "--work", wk,
                 "--params", params, "--card", a.card, "--config", NOREFIT]
            rc = run(c, f"{wk}/stdout.log", a.card)
            if rc != 0 or not os.path.exists(f"{wk}/DONE"): log(f"requant {t} failed: {wk}/stdout.log"); events(f"{a.cell}-{a.ck} re-encode FAILED ({t}), see {wk}/stdout.log"); return 1
        prev = out
    for d_ in [f"{L}/lv{i}/trunk" for i in range(len(tags) - 1)] + [f"{L}/trunk"]:
        dn = f"{d_}/.done"
        if os.path.islink(dn): os.remove(dn)               # w349's bug: requant323 symlinks the level-in's .done; never write through it
    open(f"{L}/trunk/.done", "w").write(json.dumps({"params": params, "tags": tags, "config": NOREFIT, "level_in": s["level"]}) + "\n")
    log(f"{a.cell}: re-encoded {tags} -> {L}/trunk"); return 0


def read():
    names = a.sets.split(","); tok = None
    if a.cell in ("TOP1", "TOP2"):                          # stage 4 LCS-A reads: best.json's top two end-of-run grid cells
        tok = f"{W}/reads/{a.cell}.ok"; c = json.load(open(f"{W}/best.json"))["top2"][int(a.cell[3]) - 1]
        a.cell = f"{c}-2.84e+06-lcs"; a.level = f"{W}/lv/{c}-2.84e+06/trunk"
    OUT = f"{W}/reads/{a.cell}"; os.makedirs(OUT, exist_ok=True)
    assert all(n in SETS for n in names), (names, list(SETS))
    if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names):
        if tok: open(tok, "w").write(a.cell + "\n")
        log("read done already"); return 0
    c = common(f"{Q}/w323/code/experiments/323-break-queue/qad323.py", OUT, a.level, "1024") + ["--snap-at", "none"]
    c += ["--eval-only", "sets", "--eval-sets", ",".join(f"{n}={SETS[n][0]}@{SETS[n][1]}" for n in names)]
    rc = run(c, f"{OUT}/stdout.log", a.card)
    ok = rc == 0 and all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names)
    log(f"{a.cell}: read {'done' if ok else 'FAILED'} rc {rc}")
    if not ok: events(f"{a.cell} read FAILED rc {rc} ({','.join(names)}), see {OUT}/stdout.log")
    elif tok: open(tok, "w").write(a.cell + "\n")
    return 0 if ok else 1


sys.exit({"train": train, "requant": requant, "read": read}[a.kind]())
