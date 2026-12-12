#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run349.py KIND NAME [options] (w349, INDEX #337) -- run347.py for the interleaving arms on P12's testbed: OUT dirs under /data/q27/w349 (code copy
/data/q27/w349/code), trainer qad349.py (qad347 + --streams-in-flight / --windows-per-step / --rotate / --monitor2, given through --extra). Defaults = P12's
run343 command (legacy mix, no --add, seed 1000, --Q 12288 --V 1, lr 1e-4, no spike skip, level w214 2.50, fixed eval 20k rows); --fe-every N (P12: 25).
No abort / screen rule (w349: every arm trains to the budget); one line per trainer start / end in /data/q27/w349/events.log (US Central).
KIND train / requant / read as run343 / run347 (requant: requant323 refit OFF; read: qad323 --eval-only on one card, bf16 KV, scored gen rows)."""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import fam323                      # noqa: E402

Q = "/data/q27"; W = f"{Q}/w349"; CODE = f"{W}/code"; IN = f"{Q}/w214"; MODEL = f"{Q}/models/qwen38-27b-bf16"
NOREFIT = f"{Q}/w309/L/iii_norefit/cfg.toml"
SETS = {"f2cxA": (f"{Q}/pools338/cx/golden", f"{Q}/pools314b/f2cxA.json"), "f2xcA": (f"{Q}/pools338/xc/golden", f"{Q}/pools314b/f2xcA.json"),
        "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
if os.path.exists(f"{W}/in/ldA.json"):                      # w342's LD-A once published: {"golden": DIR, "docs": FILE}
    _ld = json.load(open(f"{W}/in/ldA.json")); SETS["ldA"] = (_ld["golden"], _ld["docs"])

ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("train", "requant", "read")); ap.add_argument("name")
ap.add_argument("--mode", default="ftr", choices=("ftr", "heal", "ref")); ap.add_argument("--tags", default="down4,o19,out36,down52")
ap.add_argument("--size", default="2.50"); ap.add_argument("--level", default=None); ap.add_argument("--rows", default="2e6"); ap.add_argument("--seed", default="1000")
ap.add_argument("--lr", default="1e-4"); ap.add_argument("--Q", default="12288"); ap.add_argument("--V", default="1"); ap.add_argument("--cap", default="262144")
ap.add_argument("--state-card-gb", default="1"); ap.add_argument("--add", default=""); ap.add_argument("--legacy", action="store_true")
ap.add_argument("--spike-skip", default="0"); ap.add_argument("--seg-kl-cap", default="0"); ap.add_argument("--extra", default="")
ap.add_argument("--max-steps", default="0"); ap.add_argument("--depth-test", default="0"); ap.add_argument("--scales-lr", default=None, help="ftr / ref: also train the scales at this lr (equivalence check)")
ap.add_argument("--free-lr", default=None, help="ftr / ref: the freed tensors' lr (default --lr)")
ap.add_argument("--params", default=None, help="requant: the trainer checkpoint params.pt (default runs/NAME/ckpt-<rows>/params.pt)")
ap.add_argument("--dbg", action="store_true", help="train: through dbg343.py (per-group gradient norms before every optimizer step)")
ap.add_argument("--plan231", default=None, help="w345 train: a plan231 plan (finals corpus); replaces the legacy mix and --add")
ap.add_argument("--fe-docs", default=None, help="w345 train: the monitor docs (JSON list of calib indices; replaces --fixed-eval's pick)")
ap.add_argument("--split", default="32", help="w345 train: --split-layers K (layers 0..K-1 on the first card; HC / HFVb use 38: card B OOMs at the 245k trace's end with 32)")
ap.add_argument("--save-every", default="40", help="w345 train: state.pt every N steps")
ap.add_argument("--alloc-conf", default=None, help="w345: PYTORCH_HIP_ALLOC_CONF for the trainer (numerics-neutral; A8b's resume after its deep-trace OOM)")
ap.add_argument("--dry", action="store_true", help="w347 train: print the trainer command, check it parses with the trainer's parser, exit")
ap.add_argument("--fe-every", default="25", help="w349 train: fixed eval (and --monitor2) every N optimizer steps")
ap.add_argument("--read-f16-act", action="store_true", help="w345 read (X6): f16 activations (no --a8-int8)")
ap.add_argument("--read-bf16-head", action="store_true", help="w345 read (X6): the bf16 original head (no --head / --head-perm)")
ap.add_argument("--read-bf16-ffn", default=None, help="w345 read (X6): layers A-B whose MLP linears run dense bf16 (qad345 --bf16-layers A-B --bf16-mlp-only)")
ap.add_argument("--sets", default="f2cxA,f2xcA,lcA"); ap.add_argument("--card", default=os.environ.get("CARD", "0"))
ap.add_argument("--set-def", default=None, help="read: an extra set NAME=GOLDEN@DOCS.json (e.g. the window-invariance check's calib docs)")
ap.add_argument("--init", default=None, help="read: a trainer checkpoint params.pt whose parameters (healed scales / freed tensors) the read's student loads (qad323 --init)")
ap.add_argument("--read-split", action="store_true", help="read: two cards (qad343 --eval-only with --split-layers 32 --attn-gqa; run through pair343.sh): LD-A's long docs")
ap.add_argument("--read-gqa", action="store_true", help="read: --attn-gqa (sdpa enable_gqa, forward bitwise = the repeat path per w225; needed for docs >~ 16k on one card)")
ap.add_argument("--read-Q", default="1024", help="read: the segment length of the read (the window-invariance check reads the same docs at 1024 and 16384)")
a = ap.parse_args()
LV = f"{IN}/lv/{a.size}"
if a.set_def:
    _n, _, _r = a.set_def.partition("="); _g, _, _d = _r.partition("@"); SETS[_n] = (_g, _d)
CKN = f"ckpt-{float(a.rows):.0e}"


def log(s): print(time.strftime("%m-%d %H:%M:%S"), s, flush=True)


def env(cards):
    e = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
             PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=cards,
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
             PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    if a.alloc_conf: e["PYTORCH_HIP_ALLOC_CONF"] = a.alloc_conf
    e.pop("HIP_VISIBLE_DEVICES", None); e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def run(cmd, out_log, cards):
    log(">> " + " ".join(cmd))
    return subprocess.run(cmd, env=env(cards), stdout=open(out_log, "a"), stderr=subprocess.STDOUT).returncode


def screens_log(msg):
    """one line per trainer start / end for the lead: /data/q27/w349/events.log (US Central time)"""
    os.makedirs(W, exist_ok=True)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    with open(f"{W}/events.log", "a") as f: f.write(f"{ts} {msg}\n")


def common(script, out, level, Qlen):
    return [f"{Q}/venv/bin/python", script, out, "--model", MODEL, "--level", level, "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
            "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy",
            "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
            "--snap-at", "none", "--Q", Qlen]


def train():
    OUT = f"{W}/runs/{a.name}"; os.makedirs(OUT, exist_ok=True); ck = f"{OUT}/{CKN}"
    if os.path.exists(f"{ck}/.done") or (a.max_steps != "0" and os.path.exists(f"{OUT}/MAXSTEPS")): log(f"{a.name}: trained already"); return 0
    cards = os.environ.get("ROCR_VISIBLE_DEVICES", a.card)
    script = f"{CODE}/experiments/323-break-queue/qad323.py" if a.mode == "ref" else f"{CODE}/experiments/349-interleave/qad349.py"
    level = a.level or f"{LV}/trunk"
    c = common(script, OUT, level, "1024" if a.legacy else a.Q)
    c += ["--budgets", a.rows, "--V", "12" if a.legacy else a.V, "--seed", a.seed, "--fe-every", a.fe_every, "--save-every", a.save_every]
    c += ["--fixed-eval", "0", "--fe-docs", a.fe_docs] if a.fe_docs else ["--fixed-eval", "20000"]
    if a.mode in ("ftr", "ref"):
        tags = a.tags.split(",")
        for t in tags: fam323.check(t)
        rx = fam323.regex(tags)
        if a.scales_lr: rx = f"({rx})|(:[rc]$)"
        c += ["--lr", a.scales_lr or a.lr, "--warmup", "8", "--decay-shape", "cosine-all", "--clip-gnorm", "3", "--clip-doc", "3", "--free-key", ",".join(fam323.keys(tags, a.size)),
              "--free-eff-lr", a.free_lr or a.lr, "--train-tensors", rx]
        if a.mode == "ftr": c += ["--free-offload", "host"]
        if a.spike_skip != "0": c += ["--spike-skip", a.spike_skip]
        if a.seg_kl_cap != "0": c += ["--seg-kl-cap", a.seg_kl_cap]
    else:                                                   # heal: V1.1's recipe (scales only, flat lr, last 20 % linear decay)
        c += ["--lr", a.lr, "--decay-frac", "0.2"]
        if a.spike_skip != "0": c += ["--spike-skip", a.spike_skip]          # w345: qad345's heal-mode spike skip (run343 passed it in ftr mode only)
    if not a.legacy:
        c += ["--cap", a.cap, "--split-layers", a.split, "--attn-gqa", "--state-card-gb", a.state_card_gb]
        if a.plan231: c += ["--plan231", a.plan231]
        elif a.add: c += ["--add-calib-docs", a.add]
    if a.max_steps != "0": c += ["--max-steps", a.max_steps]
    if a.depth_test != "0": c += ["--depth-test", a.depth_test]
    if a.extra: c += a.extra.split()
    if a.dbg: c[1:2] = [f"{CODE}/experiments/343-ftr-long-context/dbg343.py", "ref" if a.mode == "ref" else "new"]
    if a.dry:                                               # parse the trainer command with the trainer's own parser (CPU, no build), print the guard flags
        code = ("import sys, json, importlib.util; sp = importlib.util.spec_from_file_location('t349', sys.argv[1]); m = importlib.util.module_from_spec(sp); "
                "sys.argv = sys.argv[1:2]; sp.loader.exec_module(m); z = m.Q.parser().parse_args(json.loads(sys.stdin.read())); "
                "print('parsed:', {k: getattr(z, k, None) for k in ('trust_ratio', 'spike_rollback', 'no_clip_doc', 'huber_row_cap', 'doc_weight', 'spike_skip', 'clip_doc', "
                "'clip_gnorm', 'lr', 'warmup', 'Q', 'V', 'seed', 'cap', 'split_layers', 'trim_cache_gb', 'fe_docs', 'plan231', 'free_offload', 'level', 'streams_in_flight', 'windows_per_step', 'rotate', 'park_host_gb', 'monitor2', 'fe_every', 'add_calib_docs', 'state_card_gb', 'budgets', 'gdn_detach_every', 'attn_detach_every')})")
        print(json.dumps(c)); r = subprocess.run([c[0], "-c", code, c[1]], input=json.dumps(c[2:]), env=env(cards), capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:]); return r.returncode
    json.dump({"argv": sys.argv, "cmd": c, "cards": cards, "time": time.strftime("%F %T")}, open(f"{OUT}/run343.json", "a")); open(f"{OUT}/run343.json", "a").write("\n")
    screens_log(f"{a.name} trainer start on cards {cards} ({' '.join(a.extra.split()) or 'no extra flag'}, spike skip {a.spike_skip})")
    t0 = time.time(); rc = run(c, f"{OUT}/stdout.log", cards)
    screens_log(f"{a.name} trainer ended rc {rc} after {(time.time() - t0) / 3600:.2f} h" + ("" if rc == 0 else f" -- FAILED, see {OUT}/stdout.log"))
    log(f"{a.name}: trainer rc {rc} in {time.time() - t0:.0f} s")
    if rc == 0 and a.max_steps != "0": open(f"{OUT}/MAXSTEPS", "w").close()
    return rc


def requant():
    R = f"{W}/runs/{a.name}"; params = a.params or f"{R}/{CKN}/params.pt"
    assert os.path.exists(params), params
    prev = a.level or f"{LV}/trunk"; tags = a.tags.split(","); L = f"{W}/lv/{a.name}"
    if os.path.exists(f"{L}/trunk/.done"): log(f"{a.name}: re-encoded already"); return 0
    for i, t in enumerate(tags):
        out = f"{L}/trunk" if i == len(tags) - 1 else f"{L}/lv{i}/trunk"; wk = f"{L}/rq-{t}"
        if not os.path.exists(f"{wk}/DONE"):
            os.makedirs(wk, exist_ok=True)
            c = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/requant323.py", t, "--size", a.size, "--level-in", prev, "--level-out", out, "--work", wk,
                 "--params", params, "--card", a.card, "--config", NOREFIT]
            rc = run(c, f"{wk}/stdout.log", a.card)
            if rc != 0 or not os.path.exists(f"{wk}/DONE"): log(f"requant {t} failed: {wk}/stdout.log"); return 1
        prev = out
    dn = f"{L}/trunk/.done"
    if os.path.islink(dn): os.remove(dn)     # w349: requant323 symlinks level-in's unchanged files (incl. .done): writing through it overwrote the shipped level's .done
    open(dn, "w").write(json.dumps({"params": params, "tags": tags, "config": NOREFIT}) + "\n")
    log(f"{a.name}: re-encoded {tags} -> {L}/trunk"); return 0


def read():
    names = a.sets.split(","); OUT = f"{W}/reads/{a.name}"; os.makedirs(OUT, exist_ok=True)
    assert all(n in SETS for n in names), (names, list(SETS))
    if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): log("read done already"); return 0
    script = f"{CODE}/experiments/343-ftr-long-context/qad343.py" if a.read_split else f"{Q}/w323/code/experiments/323-break-queue/qad323.py"
    if a.read_bf16_ffn: script = f"{CODE}/experiments/345-critic2/qad345.py"
    c = common(script, OUT, a.level or f"{LV}/trunk", a.read_Q)
    if a.read_f16_act: c.remove("--a8-int8")
    if a.read_bf16_head: i = c.index("--head"); del c[i:i + 4]; assert c[i - 1] != "--head-perm" and "--head-perm" not in c
    if a.read_bf16_ffn: c += ["--bf16-layers", a.read_bf16_ffn, "--bf16-mlp-only"]
    c += ["--eval-only", "sets", "--eval-sets", ",".join(f"{n}={SETS[n][0]}@{SETS[n][1]}" for n in names)]
    if a.init: c += ["--init", a.init]
    if a.read_gqa or a.read_split: c += ["--attn-gqa"]
    if a.read_split: c += ["--split-layers", "32"]
    rc = run(c, f"{OUT}/stdout.log", os.environ.get("ROCR_VISIBLE_DEVICES", a.card) if a.read_split else a.card)
    ok = rc == 0 and all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names)
    log(f"{a.name}: read {'done' if ok else 'FAILED'} rc {rc}"); return 0 if ok else 1


sys.exit({"train": train, "requant": requant, "read": read}[a.kind]())
