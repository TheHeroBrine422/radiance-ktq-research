#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run347.py KIND NAME [options] (w347, INDEX #335) -- run345.py (w345) for the FTR guard ablation on the FV testbed: OUT dirs under /data/q27/w347 (code
copy /data/q27/w347/code), trainer qad347.py (qad345 + the guard flags, given through --extra, e.g. --extra "--trust-ratio 1.5e-3"), and the w347 screen:
  train --abort-rule     w344's rule at monitor step 25 only (as FV) + the w347 screen at step 50: PASS iff median doc ratio vs step 0 <= 1.005 and docs worse
                         <= 35 x n / 62 (n = monitor docs with scored rows; 35 of FV's 62). Fail -> the trainer is stopped, runs/NAME/ABORT (+ SCREEN.json) written,
                         exit 0. Pass -> SCREEN.json written, /data/q27/w347/GO_LDREF touched (the FVb / V1.1 LD-A reference reads), training goes on.
run345.py's text (w345, INDEX #333), additions over run343:
  train --plan231 FILE   the trainer reads a plan231 plan (w344's finals corpus, built by mkplan344.py at V 2 x Q 8192, ranks 1) instead of the legacy mix
                         (+ --add); --fe-docs FILE = the fixed eval / monitor docs (w344's 64-doc monitor344.json), --fixed-eval 0.
  train --abort-rule     (w344 P3.4, E0 scaled to 64 docs) at monitor steps 25 and 50: median doc ratio vs step 0 > 1.02 with >= 41 / 64 docs worse -> the
                         trainer is stopped, runs/NAME/ABORT written (rule numbers inside), exit 0 (a conditional retry line needs ABORT).
  trainer = qad345.py (qad343 + --fe-docs + heal-mode --spike-skip).
w343's text:

KIND
  train   qad343 trainer (two cards: run it through pair343.sh, ROCR_VISIBLE_DEVICES = both cards) -> runs/NAME (ckpt-<rows>/params.pt, train.jsonl, fixed.jsonl,
          spike.jsonl). --mode ftr (default): free --tags from the ORIGINAL weight (host offload), only they train (w316 / w323 recipe: Adam at --lr absolute,
          warmup 8 + cosine to 0, clip-gnorm 3, clip-doc 3, fixed eval 20k rows every 25 steps). --mode heal: scale-only QAD (V1.1's recipe: all trunk log
          multipliers, flat --lr + the last 20 % linear decay, no clip-doc). --mode ref: the equivalence reference = qad323 (FTR tensors as on-card fp32
          masters, qad220's own w225 loop) with the same flags.
          Long path (default): --split-layers 32 --attn-gqa --state-card-gb G, --cap (262144), gradient window --Q (8192), --V (2), --state-card-gb 1 (a deep stream's KV parked on the host between its segments), the legacy mix + the
          qad-pool long docs (--add in/add-qad-long.json). --legacy: the w214 plan exactly as grid326 (one card, V 12 x Q 1024, cap 8192; no split).
  requant re-encode the trained tensors of runs/NAME (requant323, refit OFF = w309's iii_norefit cfg, one after another) on --level -> lv/NAME/trunk
  read    qad323 --eval-only on one card (the base reads' code path; bf16 KV, scored gen rows) of --level on --sets -> reads/NAME/eval-<set>.json
Restartable: every kind skips finished outputs (trainer resumes from state.pt)."""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import fam323                      # noqa: E402

Q = "/data/q27"; W = f"{Q}/w347"; CODE = f"{W}/code"; IN = f"{Q}/w214"; MODEL = f"{Q}/models/qwen38-27b-bf16"
NOREFIT = f"{Q}/w309/L/iii_norefit/cfg.toml"
SETS = {"f2cxA": (f"{Q}/pools338/cx/golden", f"{Q}/pools314b/f2cxA.json"), "f2xcA": (f"{Q}/pools338/xc/golden", f"{Q}/pools314b/f2xcA.json"),
        "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
if os.path.exists(f"{W}/in/ldA.json"):                      # w342's LD-A once published: {"golden": DIR, "docs": FILE}
    _ld = json.load(open(f"{W}/in/ldA.json")); SETS["ldA"] = (_ld["golden"], _ld["docs"])

ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("train", "requant", "read")); ap.add_argument("name")
ap.add_argument("--mode", default="ftr", choices=("ftr", "heal", "ref")); ap.add_argument("--tags", default="down4,o19,out36,down52")
ap.add_argument("--size", default="2.50"); ap.add_argument("--level", default=None); ap.add_argument("--rows", default="2e6"); ap.add_argument("--seed", default="1000")
ap.add_argument("--lr", default="1e-4"); ap.add_argument("--Q", default="8192"); ap.add_argument("--V", default="2"); ap.add_argument("--cap", default="262144")
ap.add_argument("--state-card-gb", default="1"); ap.add_argument("--add", default=f"{W}/in/add-qad-long.json"); ap.add_argument("--legacy", action="store_true")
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
ap.add_argument("--abort-rule", action="store_true", help="w345 train: w344's 64-doc monitor abort at steps 25 / 50")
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
    """one line per screen verdict / trainer start / trainer end for the lead: /data/q27/w347/screens.log (US Central time)"""
    os.makedirs(W, exist_ok=True)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    with open(f"{W}/screens.log", "a") as f: f.write(f"{ts} {msg}\n")


def abort_check(OUT):
    """w344 P3.4 at monitor step 25: median doc ratio vs step 0 > 1.02 with >= 41 / 64 docs worse (scaled: >= 64 %) -> abort; w347 screen at step 50:
    pass iff median <= 1.005 and worse <= 35 x n / 62 -> SCREEN.json (+ GO_LDREF on a pass); returns the abort record or None"""
    p = f"{OUT}/fixed.jsonl"
    if not os.path.exists(p): return None
    recs = [json.loads(l) for l in open(p) if l.strip()]
    z = [r for r in recs if r["step"] == 0]
    if not z: return None
    s0 = z[-1]["sums"]
    for r in recs:
        if r["step"] not in (25, 50): continue
        rat = sorted(b / a_ for a_, b in zip(s0, r["sums"]) if a_ > 0); med = rat[len(rat) // 2] if len(rat) % 2 else 0.5 * (rat[len(rat) // 2 - 1] + rat[len(rat) // 2])
        worse = sum(1 for x in rat if x > 1)
        if r["step"] == 25:
            need = -(-41 * len(rat) // 64)
            if med > 1.02 and worse >= need:
                if not os.path.exists(f"{OUT}/ABORT"): screens_log(f"{os.path.basename(OUT)} step 25: median {med:.4f}, worse {worse}/{len(rat)} -> ABORT (w344 rule)")
                return {"rule": "w344 step 25", "step": 25, "median_ratio": med, "worse": worse, "docs": len(rat), "need": need}
            continue
        lim = 35 * len(rat) // 62; ok = med <= 1.005 and worse <= lim
        rec = {"rule": "w347 screen step 50", "step": 50, "median_ratio": med, "worse": worse, "docs": len(rat), "max_worse": lim, "pass": ok,
               "mean_kl_ratio": sum(r["sums"]) / sum(s0)}
        if not os.path.exists(f"{OUT}/SCREEN.json"):
            open(f"{OUT}/SCREEN.json.part", "w").write(json.dumps(rec) + "\n"); os.replace(f"{OUT}/SCREEN.json.part", f"{OUT}/SCREEN.json")
            if ok: open(f"{W}/GO_LDREF", "a").close()
            screens_log(f"{os.path.basename(OUT)} step 50: median {med:.4f}, worse {worse}/{len(rat)} (max {lim}), mean KL ratio {rec['mean_kl_ratio']:.4f} -> "
                        + ("PASS (training goes on to 2M rows, then requant / reads)" if ok else "FAIL (stopped at step 50)"))
        if not ok: return rec
    return None


def run_watch(cmd, out_log, cards, OUT):
    """run the trainer and check the monitor abort rule every 30 s; on a fire: terminate (SIGTERM, then SIGKILL after 120 s), write OUT/ABORT"""
    log(">> " + " ".join(cmd))
    pr = subprocess.Popen(cmd, env=env(cards), stdout=open(out_log, "a"), stderr=subprocess.STDOUT)
    while pr.poll() is None:
        time.sleep(30); r = abort_check(OUT)
        if r:
            open(f"{OUT}/ABORT.part", "w").write(json.dumps(r) + "\n"); os.replace(f"{OUT}/ABORT.part", f"{OUT}/ABORT")
            pr.terminate()
            try: pr.wait(120)
            except subprocess.TimeoutExpired: pr.kill(); pr.wait()
            return 0
    return pr.returncode


def common(script, out, level, Qlen):
    return [f"{Q}/venv/bin/python", script, out, "--model", MODEL, "--level", level, "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
            "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy",
            "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8",
            "--snap-at", "none", "--Q", Qlen]


def train():
    OUT = f"{W}/runs/{a.name}"; os.makedirs(OUT, exist_ok=True); ck = f"{OUT}/{CKN}"
    if os.path.exists(f"{ck}/.done") or (a.max_steps != "0" and os.path.exists(f"{OUT}/MAXSTEPS")): log(f"{a.name}: trained already"); return 0
    cards = os.environ.get("ROCR_VISIBLE_DEVICES", a.card)
    if os.path.exists(f"{OUT}/ABORT"): log(f"{a.name}: aborted earlier ({OUT}/ABORT)"); return 0
    script = f"{CODE}/experiments/323-break-queue/qad323.py" if a.mode == "ref" else f"{CODE}/experiments/347-ftr-guards/qad347.py"
    level = a.level or f"{LV}/trunk"
    c = common(script, OUT, level, "1024" if a.legacy else a.Q)
    c += ["--budgets", a.rows, "--V", "12" if a.legacy else a.V, "--seed", a.seed, "--fe-every", "25", "--save-every", a.save_every]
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
        code = ("import sys, json, importlib.util; sp = importlib.util.spec_from_file_location('t347', sys.argv[1]); m = importlib.util.module_from_spec(sp); "
                "sys.argv = sys.argv[1:2]; sp.loader.exec_module(m); z = m.Q.parser().parse_args(json.loads(sys.stdin.read())); "
                "print('parsed:', {k: getattr(z, k, None) for k in ('trust_ratio', 'spike_rollback', 'no_clip_doc', 'huber_row_cap', 'doc_weight', 'spike_skip', 'clip_doc', "
                "'clip_gnorm', 'lr', 'warmup', 'Q', 'V', 'seed', 'cap', 'split_layers', 'trim_cache_gb', 'fe_docs', 'plan231', 'free_offload', 'level')})")
        print(json.dumps(c)); r = subprocess.run([c[0], "-c", code, c[1]], input=json.dumps(c[2:]), env=env(cards), capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:]); return r.returncode
    json.dump({"argv": sys.argv, "cmd": c, "cards": cards, "time": time.strftime("%F %T")}, open(f"{OUT}/run343.json", "a")); open(f"{OUT}/run343.json", "a").write("\n")
    screens_log(f"{a.name} trainer start on cards {cards} ({' '.join(a.extra.split()) or 'no extra flag'}, spike skip {a.spike_skip})")
    t0 = time.time(); rc = run_watch(c, f"{OUT}/stdout.log", cards, OUT) if a.abort_rule else run(c, f"{OUT}/stdout.log", cards)
    if not os.path.exists(f"{OUT}/ABORT"): screens_log(f"{a.name} trainer ended rc {rc} after {(time.time() - t0) / 3600:.2f} h" + ("" if rc == 0 else f" -- FAILED, see {OUT}/stdout.log"))
    if os.path.exists(f"{OUT}/ABORT"): log(f"{a.name}: ABORTED by the monitor rule: {open(f'{OUT}/ABORT').read().strip()}"); return 0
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
    open(f"{L}/trunk/.done", "w").write(json.dumps({"params": params, "tags": tags, "config": NOREFIT}) + "\n")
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
