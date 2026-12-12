#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run357.py KIND NAME [options] (w357, INDEX #345) -- one queue step of the joint-FTR restart. OUT under /data/q27/w357 (code copy /data/q27/w357/code).

Testbed (every arm): shipped 2.50 start (w214/lv/2.50/trunk), the finals-corpus plan231 of w344 / w345 at V 8 x Q 8192 (plan/plans/plan-heal-s<seed>.json: mkplan345
--heal-deep xg1 rebuilt at V 8, plan246 seed 1000 / 1001), long path (cap 262,144, split 32, gqa attention, window 8,192 = gradient window, state detached between
windows), R-rot interleaving: 8 streams in flight, K = 3 windows from 3 different streams per optimizer step (lead 12-12: ~12.6k rows / step), 2M rows budget,
spike skip 5 (common-1210), fixed eval = w344's 64 monitor docs (never trained), train-side chat monitor (w351's 50 docs minus the 10 this plan trains = 40;
abort x2.0 on 2 consecutive monitors), LC-A 4k monitor2 (report only), every 25 steps.

KIND train NAME   NAME's spec (spec()):
                    CHK-REF / CHK-REF2   check (a) reference = the finals-style scale heal: sp4 freed at their originals and frozen (lr 0, host offload), the scales on
                                         qad220's own single WSD schedule (--lr 2.5e-4, warmup 8, last 20 % linear), 4 steps, no clipping of the scales (clip-doc on the lr-0
                                         weights only, no clip-gnorm)
                    CHK-RES              the resume check: CHK-NEW's spec, run with --stop-at 2, then resumed to step 4
                    CHK-NEW              check (a) new: the joint host-offload trainer, --free-eff-lr 0, --scales-lr 2.5e-4, 4 steps, no clip-gnorm, clip-doc weights only
                    CHK-WO               check (c): the old weights-only FTR (scales frozen), 4 steps, for peak memory
                    CHK-DEPTH            check (c): joint, --depth-test 131072, 3 steps (memory at depth; legacy mix at V 1: 8 streams at depth would park ~70 GB)
                    WARM                 the Adam-metric warm-up: joint at scales 1e-4 / weights 5e-5, 30 steps (state.pt = the v_hat source)
                    BN                   B_noise measurement: --measure-only, shipped start, sp4 at their originals, v_hat from WARM, the whole 2M plan (~150 steps; brief: <= 200), no clipping
                    J<s><w>[-s1001]      grid cell: scales lr s in {H 2.5e-4, M 1e-4, L 5e-5}, weights lr w in {L 2.5e-5, M 5e-5, H 1e-4}; --screen: stop at step 50
                    HEAL                 the early benchmark's comparator: standard heal of shipped (nothing freed, all 720 scale vectors), HC recipe (2.5e-4, warmup 8,
                                         last 20 % linear, no clipping), same plan / order / streams
KIND requant NAME  fold NAME's trained scales (ckpt-2e+06/scales, every non-freed trunk tensor; rxq.swj.apply_level) into shipped, then re-encode the 4 freed tensors from their
                   trained masters (requant323, refit off) -> lv/NAME/trunk (HEAL: the fold only)
KIND read NAME --level DIR   qad323 --eval-only on one card (bf16 KV, scored rows, Q 1024) of --sets -> reads/NAME/eval-<set>.json
Events (US Central) -> /data/q27/w357/events.log."""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import fam323                      # noqa: E402

Q = "/data/q27"; W = f"{Q}/w357"; CODE = f"{W}/code"; IN = f"{Q}/w214"; MODEL = f"{Q}/models/qwen38-27b-bf16"; LV = f"{IN}/lv/2.50"; SHIPPED = f"{LV}/trunk"
NOREFIT = f"{Q}/w309/L/iii_norefit/cfg.toml"; TAGS = "down4,o19,out36,down52"; ROWS = "2e6"; CKN = "ckpt-2e+06"
PLAN = f"{W}/plan/plans/plan-heal-s{{seed}}.json"; FE = f"{W}/plan/ids/monitor344.json"
LCA4K = f"{Q}/pools335/lc/golden@{Q}/w335/halves/lcA.json"; CHATMON = f"{Q}/challenge/golden/calib@{W}/mon/chatmon357.json"
SETS = {"f2cxA": (f"{Q}/pools338/cx/golden", f"{Q}/pools314b/f2cxA.json"), "f2xcA": (f"{Q}/pools338/xc/golden", f"{Q}/pools314b/f2xcA.json"),
        "lcA": (f"{Q}/pools335/lc/golden", f"{Q}/w335/halves/lcA.json")}
LR_S = {"H": 2.5e-4, "M": 1e-4, "L": 5e-5}; LR_W = {"L": 2.5e-5, "M": 5e-5, "H": 1e-4}
GRID = [f"J{s}{w}" for s in "HML" for w in "LMH"]
SCREEN_STEP = 50
EXPECT_TRAINABLE = {"joint": 718, "ref": 718, "measure": 718, "wonly": 4, "heal": 720}   # run.log "trainable: N vectors" (w356: 714 scale vectors + 4 masters; heal 720)

ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("train", "requant", "read")); ap.add_argument("name")
ap.add_argument("--screen", action="store_true", help="train (grid): stop at step 50 (state.pt kept; the full run resumes from it)")
ap.add_argument("--stop-at", type=int, default=0, help="train (the resume check): stop at this step (state.pt kept), no marker")
ap.add_argument("--level", default=None); ap.add_argument("--sets", default="f2cxA,f2xcA,lcA"); ap.add_argument("--card", default=os.environ.get("CARD", "0"))
ap.add_argument("--dry", action="store_true", help="train: print the trainer command, parse it with the trainer's parser, exit")
a = ap.parse_args()


def log(s): print(time.strftime("%m-%d %H:%M:%S"), s, flush=True)


def events(msg):
    os.makedirs(W, exist_ok=True)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    with open(f"{W}/events.log", "a") as f: f.write(f"{ts} {msg}\n")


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


def common(script, out, Qlen, seed=1000):
    return [f"{Q}/venv/bin/python", script, out, "--model", MODEL, "--level", SHIPPED, "--chunks", f"@{IN}/chunks214.txt", "--calib", f"{Q}/challenge/golden/calib",
            "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy",
            "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--Q", Qlen]


def spec(name):
    """{kind: joint | ref | wonly | measure | heal, lr_s, lr_w, seed, steps (0 = to the budget), extra}"""
    if name in ("CHK-REF", "CHK-REF2"): return {"kind": "ref", "lr_s": 2.5e-4, "lr_w": 0.0, "seed": 1000, "steps": 4, "extra": []}
    if name in ("CHK-NEW", "CHK-RES"): return {"kind": "joint", "lr_s": 2.5e-4, "lr_w": 0.0, "seed": 1000, "steps": 4, "extra": [], "clip_gnorm": "0"}
    if name == "CHK-WO": return {"kind": "wonly", "lr_s": 0.0, "lr_w": 5e-5, "seed": 1000, "steps": 4, "extra": []}
    if name == "CHK-DEPTH": return {"kind": "joint", "lr_s": 1e-4, "lr_w": 5e-5, "seed": 1000, "steps": 3, "legacy": True, "extra": ["--depth-test", "131072"]}
    if name == "WARM": return {"kind": "joint", "lr_s": 1e-4, "lr_w": 5e-5, "seed": 1000, "steps": 30, "extra": []}
    if name == "BN": return {"kind": "measure", "lr_s": 0.0, "lr_w": 0.0, "seed": 1000, "steps": 0, "extra": ["--bn-adam-from", f"{W}/runs/WARM/state.pt"]}
    if name == "HEAL": return {"kind": "heal", "lr_s": 2.5e-4, "lr_w": 0.0, "seed": 1000, "steps": 0, "extra": []}
    base, _, sfx = name.partition("-")
    if base in GRID and sfx in ("", "s1001"):
        return {"kind": "joint", "lr_s": LR_S[base[1]], "lr_w": LR_W[base[2]], "seed": 1001 if sfx else 1000, "steps": 0, "extra": []}
    raise SystemExit(f"unknown run {name}")


def trainer_cmd(OUT, s):
    tags = TAGS.split(","); [fam323.check(t) for t in tags]; keys = ",".join(fam323.keys(tags, "2.50"))
    c = common(f"{CODE}/experiments/357-joint-ftr/qad357.py", OUT, "8192")
    c += ["--budgets", ROWS, "--seed", str(s["seed"]), "--exact-ckpt-names", "--snap-at", "none", "--cap", "262144", "--split-layers", "32", "--attn-gqa", "--state-card-gb", "1"]
    if s.get("legacy"): c += ["--V", "1"]                    # CHK-DEPTH: the legacy mix, one stream (every document after 131k synthetic positions: 8 open streams would park ~70 GB)
    else: c += ["--V", "8", "--plan231", PLAN.format(seed=s["seed"]), "--streams-in-flight", "8", "--windows-per-step", "3", "--rotate"]
    k = s["kind"]
    if k == "measure" or a.name.startswith("CHK"): c += ["--fixed-eval", "0", "--fe-every", "100000", "--save-every", "100000" if k == "measure" else "10"]
    else: c += ["--fixed-eval", "0", "--fe-docs", FE, "--fe-every", "25", "--save-every", "10", "--monitor2", f"lcA4k={LCA4K}", "--monitor-chat", f"chatmon={CHATMON}"]
    if k in ("joint", "wonly", "measure"):
        lw = f"{s['lr_w']:.6g}"
        c += ["--free-key", keys, "--free-offload", "host", "--lr", lw if s["lr_w"] > 0 else "1e-4", "--free-eff-lr", lw, "--warmup-frac", "1/20", "--decay-shape", "cosine-all",
              "--clip-doc", "3", "--clip-gnorm", "0" if k == "measure" else s.get("clip_gnorm", "3")]
        if k == "joint": c += ["--scales-lr", f"{s['lr_s']:.6g}", "--scales-warmup", "8", "--scales-decay-frac", "0.2", "--clip-doc-scope", "weights"]
        if k == "wonly": c += ["--train-tensors", fam323.regex(tags)]
        if k == "measure": c += ["--measure-only"]
    elif k == "ref":                                         # qad220's own scale heal schedule (one schedule, scales at --lr); freed tensors at lr 0 (host offload:
        c += ["--free-key", keys, "--free-offload", "host", "--lr", f"{s['lr_s']:.6g}", "--free-eff-lr", "0", "--warmup", "8", "--decay-frac", "0.2",   # fp32 masters + Adam
              "--clip-doc", "3", "--clip-doc-scope", "weights", "--clip-gnorm", "0"]          # on the cards risk an OOM; clip-doc on the lr-0 weights only: the scales unclipped as in NEW)
    elif k == "heal":                                        # HC's recipe (w345): lr 2.5e-4, warmup 8, last 20 % linear; no clipping
        c += ["--lr", f"{s['lr_s']:.6g}", "--warmup", "8", "--decay-frac", "0.2"]
    if k in ("joint", "heal", "wonly") and not a.name.startswith("CHK"): c += ["--spike-skip", "5"]     # the checks compare 4 steps without any step guard
    if s["steps"]: c += ["--max-steps", str(s["steps"])]
    if a.screen: c += ["--max-steps", str(SCREEN_STEP)]
    if a.stop_at: c += ["--max-steps", str(a.stop_at)]
    return c + list(s.get("extra", []))


def settle(name, why):
    """fin/NAME = this run is settled for ana357 final (read done, or no read will come: dropped / aborted -> runs/NAME/NOREAD)"""
    os.makedirs(f"{W}/fin", exist_ok=True)
    if why != "read": os.makedirs(f"{W}/runs/{name}", exist_ok=True); open(f"{W}/runs/{name}/NOREAD", "w").write(why + "\n")
    open(f"{W}/fin/{name}", "w").write(why + "\n")


def last_step(OUT):
    p = f"{OUT}/train.jsonl"
    if not os.path.exists(p): return 0
    st = [json.loads(l)["step"] for l in open(p) if l.strip() and '"what": "main"' in l]
    return max(st) if st else 0


def train():
    OUT = f"{W}/runs/{a.name}"; os.makedirs(OUT, exist_ok=True); s = spec(a.name)
    if os.path.exists(f"{OUT}/END357.json"): log(f"{a.name}: ended already"); return 0
    if os.path.exists(f"{OUT}/TRAINABLE_MISMATCH"): log(f"{a.name}: trainable mismatch, stopped (see events.log)"); return 0
    if a.screen and os.path.exists(f"{OUT}/S50.json"): log(f"{a.name}: screened already"); return 0
    if s["steps"] and os.path.exists(f"{OUT}/MAXSTEPS"): log(f"{a.name}: done already"); return 0
    if a.stop_at and last_step(OUT) >= a.stop_at: log(f"{a.name}: at step {a.stop_at} already"); return 0
    sp = f"{OUT}/spec357.json"
    if os.path.exists(sp): assert json.load(open(sp)) == s, f"{a.name}: spec changed since the first start"
    else: json.dump(s, open(sp, "w"))
    cards = os.environ.get("ROCR_VISIBLE_DEVICES", a.card); c = trainer_cmd(OUT, s)
    if a.dry:
        code = ("import sys, json, importlib.util; sp = importlib.util.spec_from_file_location('t357', sys.argv[1]); m = importlib.util.module_from_spec(sp); "
                "sys.argv = sys.argv[1:2]; sp.loader.exec_module(m); z = m.Q.parser().parse_args(json.loads(sys.stdin.read())); "
                "print('parsed:', {k: getattr(z, k, None) for k in ('lr', 'free_eff_lr', 'scales_lr', 'scales_warmup', 'scales_decay_frac', 'warmup', 'warmup_frac', 'decay_shape', "
                "'decay_frac', 'clip_doc', 'clip_doc_scope', 'clip_gnorm', 'spike_skip', 'budgets', 'V', 'Q', 'seed', 'plan231', 'streams_in_flight', 'windows_per_step', 'rotate', "
                "'fe_docs', 'monitor_chat', 'monitor2', 'free_offload', 'train_tensors', 'measure_only', 'bn_adam_from', 'max_steps', 'depth_test')})")
        print(json.dumps(c)); r = subprocess.run([c[0], "-c", code, c[1]], input=json.dumps(c[2:]), env=env(cards), capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:]); return r.returncode
    if s["kind"] == "measure" and os.path.isdir(OUT) and os.path.exists(f"{OUT}/bn357.jsonl"):    # measure-only never resumes: an earlier attempt moves aside
        k = 1
        while os.path.exists(f"{OUT}.part{k}"): k += 1
        os.replace(OUT, f"{OUT}.part{k}"); os.makedirs(OUT); json.dump(s, open(sp, "w")); log(f"earlier measurement attempt -> {OUT}.part{k}")
    if os.path.exists(f"{OUT}/STOP") and not os.path.exists(f"{OUT}/ABORT351.json"):
        os.rename(f"{OUT}/STOP", f"{OUT}/STOP.{int(time.time())}"); log("removed a non-abort STOP before resuming")
    with open(f"{OUT}/run357.json", "a") as f: f.write(json.dumps({"argv": sys.argv, "cmd": c, "cards": cards, "spec": s, "time": time.strftime("%F %T")}) + "\n")
    events(f"{a.name} start on cards {cards} ({s['kind']}, lr_s {s['lr_s']:g}, lr_w {s['lr_w']:g}, plan seed {s['seed']}"
           + (", screen to step 50" if a.screen else "") + (f", {s['steps']} steps" if s["steps"] else "") + ")")
    t0 = time.time(); rc = run(c, f"{OUT}/stdout.log", cards); h = (time.time() - t0) / 3600
    with open(f"{OUT}/wall357.jsonl", "a") as f: f.write(json.dumps({"start": t0, "hours": h, "cards": cards, "rc": rc, "screen": a.screen}) + "\n")
    tl = [l for l in open(f"{OUT}/run.log") if "trainable:" in l] if os.path.exists(f"{OUT}/run.log") else []
    tline = tl[-1].strip()[9:] if tl else "no trainable line"
    want_n = EXPECT_TRAINABLE.get(s["kind"]); got_n = int(tline.split("trainable: ")[1].split()[0]) if "trainable: " in tline else None
    if want_n is not None and got_n is not None and got_n != want_n:      # user 12-12: a run whose trainable set does not match is stopped and reported, not read
        open(f"{OUT}/TRAINABLE_MISMATCH", "w").write(tline + "\n"); settle(a.name, f"trainable {got_n} != {want_n}")
        events(f"{a.name} TRAINABLE MISMATCH ({tline}; expected {want_n} vectors): STOPPED, not read -- the chain after it waits for the lead"); return 0
    if os.path.exists(f"{OUT}/ABORT351.json"):
        z = json.load(open(f"{OUT}/ABORT351.json")); settle(a.name, f"aborted at step {z['step']}")      # NOREAD before END357 (the requant line's skipif)
        json.dump({"status": "aborted", "rc": rc, "abort": z}, open(f"{OUT}/END357.json", "w"))
        if a.screen: json.dump({"status": "aborted", "step": z["step"]}, open(f"{OUT}/S50.json", "w"))
        events(f"{a.name} ABORTED by the chat monitor at step {z['step']} after {h:.2f} h ({tline})"); return 0
    if s["steps"] or a.screen or a.stop_at:
        want = a.stop_at or (SCREEN_STEP if a.screen else s["steps"]); got = last_step(OUT)
        if rc == 0 and got >= want:
            if a.stop_at: pass
            elif a.screen: json.dump({"status": "screened", "step": got}, open(f"{OUT}/S50.json", "w"))
            else: open(f"{OUT}/MAXSTEPS", "w").close()
            events(f"{a.name} reached step {got} after {h:.2f} h ({tline})"); return 0
        events(f"{a.name} ended rc {rc} at step {got} of {want} after {h:.2f} h -- FAILED this attempt (retry = resume), see {OUT}/stdout.log"); return 1
    if os.path.exists(f"{OUT}/{CKN}/.done"):
        json.dump({"status": "done", "rc": rc}, open(f"{OUT}/END357.json", "w")); events(f"{a.name} DONE (2M rows) after {h:.2f} h ({tline})"); return 0
    events(f"{a.name} ended rc {rc} after {h:.2f} h WITHOUT its final checkpoint -- FAILED this attempt (retry = resume), see {OUT}/stdout.log"); return 1


def requant():
    R = f"{W}/runs/{a.name}"; ck = f"{R}/{CKN}"; L = f"{W}/lv/{a.name}"; s = spec(a.name)
    if not os.path.exists(f"{ck}/.done"): log(f"missing {ck}"); return 1
    if os.path.exists(f"{L}/trunk/.done") and not os.path.islink(f"{L}/trunk/.done"): log("built already"); return 0
    t0 = time.time()
    fold = f"{L}/trunk" if s["kind"] == "heal" else f"{L}/fold/trunk"
    if not os.path.exists(f"{fold}/.done"):
        sys.path.insert(0, f"{CODE}/tools/pipeline")
        from rxq import swj
        n = swj.apply_level(SHIPPED, ck, fold); log(f"fold: {n} scale vectors changed -> {fold}")
        open(f"{fold}/.done", "w").write(json.dumps({"src": SHIPPED, "scales": ck}) + "\n")
    if s["kind"] == "heal":
        events(f"{a.name} level built (scales folded into shipped, {(time.time() - t0) / 60:.1f} min)"); return 0
    tags = TAGS.split(","); prev = fold; params = f"{ck}/params.pt"
    for i, t in enumerate(tags):
        out = f"{L}/trunk" if i == len(tags) - 1 else f"{L}/lv{i}/trunk"; wk = f"{L}/rq-{t}"
        if not os.path.exists(f"{wk}/DONE"):
            os.makedirs(wk, exist_ok=True)
            c = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/requant323.py", t, "--size", "2.50", "--level-in", prev, "--level-out", out, "--work", wk,
                 "--params", params, "--card", a.card, "--config", NOREFIT]
            rc = run(c, f"{wk}/stdout.log", a.card)
            if rc != 0 or not os.path.exists(f"{wk}/DONE"): events(f"{a.name} re-encode FAILED ({t}), see {wk}/stdout.log"); return 1
        prev = out
    for d_ in [f"{L}/lv{i}/trunk" for i in range(len(tags) - 1)] + [f"{L}/trunk"]:
        if os.path.islink(f"{d_}/.done"): os.remove(f"{d_}/.done")          # w349's bug: requant323 symlinks the level-in's .done
    open(f"{L}/trunk/.done", "w").write(json.dumps({"params": params, "tags": tags, "config": NOREFIT, "fold": fold}) + "\n")
    m = (time.time() - t0) / 60
    with open(f"{W}/runs/{a.name}/wall357.jsonl", "a") as f: f.write(json.dumps({"requant_min": m, "card": a.card}) + "\n")
    events(f"{a.name} level built (fold + re-encode of {TAGS}, {m:.1f} card-min)"); return 0


def read():
    names = a.sets.split(","); OUT = f"{W}/reads/{a.name}"; os.makedirs(OUT, exist_ok=True)
    if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names): log("read done already"); return 0
    c = common(f"{CODE}/experiments/323-break-queue/qad323.py", OUT, "1024") + ["--snap-at", "none"]
    c[c.index("--level") + 1] = a.level
    c += ["--eval-only", "sets", "--eval-sets", ",".join(f"{n}={SETS[n][0]}@{SETS[n][1]}" for n in names)]
    rc = run(c, f"{OUT}/stdout.log", a.card)
    ok = rc == 0 and all(os.path.exists(f"{OUT}/eval-{n}.json") for n in names)
    if not ok: events(f"{a.name} read FAILED rc {rc}, see {OUT}/stdout.log")
    else:
        settle(a.name, "read"); z = {n: json.load(open(f"{OUT}/eval-{n}.json"))["kl_row"] for n in names}
        events(f"{a.name} read done: " + ", ".join(f"{n} KL {v:.5f}" for n, v in z.items()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit({"train": train, "requant": requant, "read": read}[a.kind]())
