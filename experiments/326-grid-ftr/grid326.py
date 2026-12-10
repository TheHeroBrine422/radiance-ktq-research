#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""grid326.py run --rounds A-B --card N [--pass NAME] [options] (w326, INDEX #312) -- the sliding-grid free-then-requant pass: a restartable driver of ROUNDS.

Round k (schedule.json, fixed once by mkschedule326.py): 4 MLP down_proj at layers n + 16 i and 4 mixer writers (3 GDN linear_attn.out_proj + 1 attention self_attn.o_proj)
near n + 8 + 16 i. Each round, on one card:
  T  train the round's 8 tensors JOINTLY (w316 / w323 recipe = probe323's command: free from the ORIGINAL weight, Adam lr 1e-4 absolute, warmup 8 + cosine, clip-gnorm 3,
     clip-doc 3, V 12 x Q 1024, 2 M rows of the w214 plan) on top of the CURRENT level (the shipped trunk for round 1, the previous round's level after) with
     qad326.py --free-offload adam (the freed tensors' Adam state on the host);
  R  re-encode each trained tensor at its shipped K (requant323.py: the production quantizer + C9 for the writers) and swap it into the level, one after another
     (PASS/rNN/lv<i>/trunk; the last = PASS/rNN/lv/trunk = the next round's input). Tensors not trained in this round are never re-encoded. The trained scales are dropped
     (the level keeps the shipped scales of every other tensor; the rq form, as w323), but kept on disk for a later check: PASS/rNN/train/ckpt-*/scales/;
  E  read the new level on F-CX A / F-XC A (half A only; qad326 --eval-only, the trainer's forward, bf16 KV, scored rows) -> PASS/rNN/read/eval-<set>.json;
  A  paired per-document HL ratio + 90 % document-bootstrap CI + tail guard vs the shipped 2.50 (w323's base2.50 read) and vs the previous round (the marginal gain);
     one line per round in PASS/rounds.jsonl and PASS/rounds.log; CLN deletes state.pt and params.pt (keeps scales/ and the trained weights rq-*/ckpt/t.safetensors).
Tail watch (lead 12-10, w331): every round also reports the ratio vs shipped of the F-CX A docs --tail-docs (cx-0033 / 0037 / 0046 / 0049: long wildchat chats that FTR
hurts) + their geometric mean, the > 1.5x / > 2x document counts and F-XC A's 5 worst documents; a geometric mean > --tail-pause (3) writes PASS/STOP after the round (paused).
Stop rule: two consecutive rounds each with a marginal gain < --stop-gain (0.3 %) on both pools -> PASS/STOPPED (the reason) and exit 0.
`touch PASS/STOP` = stop at the next step boundary (exit 0; rerun after removing it to go on). Every step is skipped when its output exists (rerun = resume).
OOM in training: PASS/rNN/OOM and exit 3 (no automatic fallback: the next choice -- V 6 or split halves -- is the lead's).

Smoke / other uses: --tags T1,.. (one custom round instead of the schedule), --docs N (the first N documents of each half), --rows, --max-steps, --check-base (also read
the base level through this path and compare per document with the base read), --size (the shipped size whose trunk / head / map give K)."""
import argparse, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import fam323                      # noqa: E402
import robust_paired as rp         # noqa: E402
import numpy as np                 # noqa: E402

Q = "/data/q27"; W = os.environ.get("GRID326_ROOT", f"{Q}/w326"); CODE = f"{W}/code"; IN = f"{Q}/w214"; MODEL = f"{Q}/models/qwen38-27b-bf16"; W323 = f"{Q}/w323"
POOLS = {"cxA": f"{Q}/pools314/cx/golden", "xcA": f"{Q}/pools314/xc/golden"}

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "table"))
ap.add_argument("--rounds", default="1-8"); ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--pass", dest="pas", default="pass1")
ap.add_argument("--size", default="2.50"); ap.add_argument("--rows", default="2e6"); ap.add_argument("--seed0", type=int, default=1000, help="round k trains with data-order seed seed0 + k - 1")
ap.add_argument("--offload", default="host"); ap.add_argument("--V", default="12"); ap.add_argument("--max-steps", default="0")
ap.add_argument("--tags", default=None); ap.add_argument("--docs", type=int, default=0); ap.add_argument("--check-base", action="store_true")
ap.add_argument("--base-reads", default=None, help="default: w323's reads/base<size>"); ap.add_argument("--stop-gain", type=float, default=0.003)
ap.add_argument("--tail-docs", default="33,37,46,49", help="lead 12-10 (w331): F-CX A documents (golden indices = f314-cx-NNNN) whose ratio vs shipped is reported every round")
ap.add_argument("--tail-pause", type=float, default=3.0, help="pause (PASS/STOP) after a round whose tail docs' geometric-mean ratio vs shipped exceeds this")
ap.add_argument("--keep-params", action="store_true", help="keep ckpt params.pt / state.pt after the round (smoke)")
ap.add_argument("--train-only", action="store_true", help="w340: stop after T + R (no F-CX A / F-XC A read, no analysis): the caller reads the level (PASS/rNN/lv/trunk)")
a = ap.parse_args()
LV = f"{IN}/lv/{a.size}"; P = f"{W}/{a.pas}"; os.makedirs(P, exist_ok=True)
BASE = a.base_reads or f"{W323}/reads/base{a.size}"
SETS = ("cxA", "xcA")
CKN = f"ckpt-{float(a.rows):.0e}"


def log(s):
    line = time.strftime("%m-%d %H:%M:%S") + " " + s
    print(line, flush=True); open(f"{P}/driver.log", "a").write(line + "\n")


def env():
    e = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{CODE}/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
             PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", ROCR_VISIBLE_DEVICES=a.card, CARD=a.card,
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864",
             PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    e.pop("HIP_VISIBLE_DEVICES", None); e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def stop_check():
    if os.path.exists(f"{P}/STOP"): log("STOP file present: exiting at a step boundary"); sys.exit(0)


def halves():
    """the read documents: w323's half-A lists (cxA / xcA), or their first --docs documents"""
    out = {}
    for n in SETS:
        src = f"{W323}/halves/{n}.json"
        if a.docs:
            dst = f"{P}/halves-{n}-{a.docs}.json"
            if not os.path.exists(dst): json.dump(json.load(open(src))[:a.docs], open(dst, "w"))
            out[n] = dst
        else: out[n] = src
    return out


def common(level):
    return [f"{Q}/venv/bin/python", f"{CODE}/experiments/326-grid-ftr/qad326.py", None, "--model", MODEL, "--level", level, "--chunks", f"@{IN}/chunks214.txt",
            "--calib", f"{Q}/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--head", f"{LV}/head",
            "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew",
            "--a8-int8", "--snap-at", "none", "--Q", "1024"]


def run(cmd, out_log):
    log(">> " + " ".join(cmd))
    return subprocess.run(cmd, env=env(), stdout=open(out_log, "a"), stderr=subprocess.STDOUT).returncode


def train(R, k, tags, level):
    OUT = f"{R}/train"; os.makedirs(OUT, exist_ok=True); ck = f"{OUT}/{CKN}"
    if os.path.exists(f"{ck}/.done") or (a.max_steps != "0" and os.path.exists(f"{OUT}/MAXSTEPS")): return
    c = common(level); c[2] = OUT
    c += ["--budgets", a.rows, "--V", a.V, "--lr", "1e-4", "--warmup", "8", "--decay-shape", "cosine-all", "--seed", str(a.seed0 + k - 1), "--fixed-eval", "20000",
          "--fe-every", "25", "--save-every", "40", "--clip-gnorm", "3", "--clip-doc", "3", "--free-key", ",".join(fam323.keys(tags, a.size)), "--free-eff-lr", "1e-4",
          "--train-tensors", fam323.regex(tags), "--free-offload", a.offload]
    if a.max_steps != "0": c += ["--max-steps", a.max_steps]
    t0 = time.time(); rc = run(c, f"{OUT}/stdout.log")
    if rc != 0:
        t = open(f"{OUT}/stdout.log", errors="replace").read()[-20000:]
        if re.search(r"OutOfMemoryError|out of memory|HIP out of memory", t):
            open(f"{R}/OOM", "w").write(f"OOM in training ({time.strftime('%m-%d %H:%M')}, offload {a.offload}, V {a.V}); see train/stdout.log\n")
            log(f"OOM in round {k} training: {R}/OOM -- stopping (the fallback is the lead's call)"); sys.exit(3)
        sys.exit(f"trainer failed rc={rc}: {OUT}/stdout.log")
    if a.max_steps != "0": open(f"{OUT}/MAXSTEPS", "w").close()
    else: assert os.path.exists(f"{ck}/.done"), ck
    log(f"round {k}: trained {tags} in {time.time() - t0:.0f} s")


def requant(R, tags, level):
    prev = level; ck = f"{R}/train/{CKN}"
    for i, t in enumerate(tags):
        stop_check()
        out = f"{R}/lv/trunk" if i == len(tags) - 1 else f"{R}/lv{i}/trunk"; wk = f"{R}/rq-{t}"
        if not os.path.exists(f"{wk}/DONE"):
            c = [f"{Q}/venv/bin/python", f"{CODE}/experiments/323-break-queue/requant323.py", t, "--size", a.size, "--level-in", prev, "--level-out", out, "--work", wk,
                 "--params", f"{ck}/params.pt", "--card", a.card]
            os.makedirs(wk, exist_ok=True); rc = run(c, f"{wk}/stdout.log")
            assert rc == 0 and os.path.exists(f"{wk}/DONE"), f"requant {t} failed: {wk}/stdout.log"
        prev = out
    return prev


def read(name, level):
    OUT = f"{P}/reads/{name}" if not name.startswith("/") else name; os.makedirs(OUT, exist_ok=True)
    if all(os.path.exists(f"{OUT}/eval-{n}.json") for n in SETS): return OUT
    hv = halves(); c = common(level); c[2] = OUT
    c += ["--eval-only", "sets", "--eval-sets", ",".join(f"{n}={POOLS[n]}@{hv[n]}" for n in SETS)]
    rc = run(c, f"{OUT}/stdout.log"); assert rc == 0 and all(os.path.exists(f"{OUT}/eval-{n}.json") for n in SETS), f"read failed: {OUT}/stdout.log"
    return OUT


def docs_of(d, n):
    r = json.load(open(f"{d}/eval-{n}.json")); return {x["i"]: (x["kl_sum"], x["rows"]) for x in r["docs"] if x["rows"] > 0}


def paired(da, db, n):
    A_, B_ = docs_of(da, n), docs_of(db, n); ks = sorted(set(A_) & set(B_))
    A = np.array([A_[x][0] for x in ks]); B = np.array([B_[x][0] for x in ks]); N = np.array([A_[x][1] for x in ks])
    c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B); r = B / A
    return {"docs": len(ks), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "gt1.5": int((r > 1.5).sum()), "gt2": int((r > 2).sum()),
            "better": int((B < A).sum()), "worse": int((B > A).sum()), "guard_fired": fired, "guard_reasons": g["reasons"], "excess_mass": g["excess_mass"],
            "kl_a": float(A.sum() / N.sum()), "kl_b": float(B.sum() / N.sum()), "max_abs_doc_diff": float(np.abs(B - A).max())}


def tail_report(da, db):
    """lead 12-10 (w331): the watched F-CX A documents' ratios vs shipped + their geometric mean, and F-XC A's 5 worst documents (ratio vs shipped)"""
    A_, B_ = docs_of(da, "cxA"), docs_of(db, "cxA"); ids = [int(x) for x in a.tail_docs.split(",") if x]
    r = {i: B_[i][0] / A_[i][0] for i in ids if i in A_ and i in B_}
    gm = float(np.exp(np.mean(np.log(list(r.values()))))) if r else None
    X_, Y_ = docs_of(da, "xcA"), docs_of(db, "xcA"); rx = sorted(((Y_[i][0] / X_[i][0], i) for i in set(X_) & set(Y_)), reverse=True)[:5]
    return {"cx_tail": {f"cx-{i:04d}": round(v, 4) for i, v in r.items()}, "cx_tail_gm": gm, "xc_worst5": [[f"xc-{i:04d}", round(v, 4)] for v, i in rx]}


def train_stats(R):
    pk, wall = None, None
    tj = f"{R}/train/train.jsonl"
    if os.path.exists(tj):
        for l in open(tj):
            try: z = json.loads(l)
            except ValueError: continue
            if z.get("peak_gib") is not None: pk = max(pk or 0, z["peak_gib"])
    m = re.findall(r"train wall (\d+) s", open(f"{R}/train/stdout.log", errors="replace").read()) if os.path.exists(f"{R}/train/stdout.log") else []
    if m: wall = int(m[-1])
    return pk, wall


def schedule():
    if a.tags: return [{"round": 1, "offset": None, "tags": a.tags.split(",")}]
    s = json.load(open(os.path.join(HERE, "schedule.json")))
    lo, _, hi = a.rounds.partition("-"); want = range(int(lo), int(hi or lo) + 1)
    return [r for r in s["rounds"] if r["round"] in want]


def level_before(k):
    return f"{LV}/trunk" if k == 1 else f"{P}/r{k - 1:02d}/lv/trunk"


def main_run():
    rounds = schedule(); log(f"grid326 run: pass {a.pas}, rounds {[r['round'] for r in rounds]}, card {a.card}, rows {a.rows}, offload {a.offload}, docs {a.docs or 'all'}")
    if os.path.exists(f"{P}/STOPPED"): log("pass stopped by the stop rule before: " + open(f"{P}/STOPPED").read().strip()); return
    if a.check_base:
        stop_check(); rb = read("base-check", f"{LV}/trunk")
        for n in SETS:
            x = paired(BASE, rb, n); log(f"check-base {n}: {x['docs']} docs, HL {x['hl']:.6f}, rom {x['rom']:.6f}, max |doc diff| {x['max_abs_doc_diff']:.3g}")
    for r in rounds:
        k, tags = r["round"], r["tags"]; R = f"{P}/r{k:02d}"; os.makedirs(R, exist_ok=True)
        for t in tags: fam323.check(t)
        level = level_before(k)
        assert os.path.exists(level), f"round {k}: its input level {level} does not exist (run the rounds in order)"
        if os.path.exists(f"{R}/OOM"): log(f"round {k}: OOM before ({open(f'{R}/OOM').read().strip()}): remove {R}/OOM to retry"); sys.exit(3)
        if os.path.exists(f"{R}/round.json"): log(f"round {k} done already"); continue
        stop_check(); t0 = time.time(); train(R, k, tags, level)
        if a.max_steps != "0": log(f"round {k}: --max-steps {a.max_steps} run done (a memory probe: no requant / read)"); return
        stop_check(); t1 = time.time(); lv = requant(R, tags, level); t2 = time.time()
        if a.train_only:
            open(f"{R}/TRAINED", "w").write(lv + "\n"); log(f"round {k}: --train-only: trained + re-encoded -> {lv} (no read)"); continue
        stop_check(); rd = read(f"r{k:02d}", lv); t3 = time.time()
        prev_rd = f"{P}/reads/r{k - 1:02d}" if k > 1 else BASE
        pk, wall = train_stats(R)
        rec = {"round": k, "offset": r["offset"], "tags": tags, "level": lv, "peak_gib": pk, "train_wall_s": wall, "train_s": round(t1 - t0), "requant_s": round(t2 - t1),
               "read_s": round(t3 - t2), "vs_base": {n: paired(BASE, rd, n) for n in SETS}, "vs_prev": {n: paired(prev_rd, rd, n) for n in SETS},
               "tail": tail_report(BASE, rd), "requant": {t: json.load(open(f"{R}/rq-{t}/result.json"))["per_key"] for t in tags}}
        json.dump(rec, open(f"{R}/round.json.part", "w"), indent=1); os.replace(f"{R}/round.json.part", f"{R}/round.json")
        open(f"{P}/rounds.jsonl", "a").write(json.dumps(rec) + "\n")
        vb, vp = rec["vs_base"], rec["vs_prev"]
        line = (f"ROUND {k} ({' '.join(tags)}): vs shipped HL cx {vb['cxA']['hl']:.4f} [{vb['cxA']['ci'][0]:.4f}, {vb['cxA']['ci'][1]:.4f}] xc {vb['xcA']['hl']:.4f} "
                f"[{vb['xcA']['ci'][0]:.4f}, {vb['xcA']['ci'][1]:.4f}]; marginal cx {vp['cxA']['hl']:.4f} xc {vp['xcA']['hl']:.4f}; guard vs shipped "
                f"cx {int(vb['cxA']['guard_fired'])} ({vb['cxA']['gt1.5']} > 1.5x) xc {int(vb['xcA']['guard_fired'])} ({vb['xcA']['gt1.5']} > 1.5x); peak {pk} GiB; "
                f"train {rec['train_s']} s, requant {rec['requant_s']} s, read {rec['read_s']} s")
        tl = rec["tail"]
        line += (f"\n    tail: cx docs vs shipped {tl['cx_tail']} (geo-mean {'n/a' if tl['cx_tail_gm'] is None else round(tl['cx_tail_gm'], 3)}); > 1.5x / > 2x docs cx {vb['cxA']['gt1.5']} / {vb['cxA']['gt2']}, "
                 f"xc {vb['xcA']['gt1.5']} / {vb['xcA']['gt2']}; xc worst 5 {tl['xc_worst5']}")
        log(line); open(f"{P}/rounds.log", "a").write(line + "\n")
        if not a.keep_params:
            for f in (f"{R}/train/state.pt", f"{R}/train/{CKN}/params.pt"):
                if os.path.exists(f): os.remove(f)
        if tl["cx_tail_gm"] is not None and tl["cx_tail_gm"] > a.tail_pause:
            msg = f"round {k}: the watched F-CX A docs' geometric-mean ratio vs shipped is {tl['cx_tail_gm']:.2f} > {a.tail_pause} (lead 12-10 tail rule): paused"
            open(f"{P}/STOP", "w").write(msg + "\n"); log("PAUSED: " + msg); return
        small = lambda x: all(1 - x[n]["hl"] < a.stop_gain for n in SETS)
        done = [json.load(open(f"{P}/r{j:02d}/round.json")) for j in (k - 1, k) if j >= 1 and os.path.exists(f"{P}/r{j:02d}/round.json")]
        if not a.tags and len(done) == 2 and all(small(d["vs_prev"]) for d in done):
            msg = f"rounds {k - 1} and {k} each gained < {100 * a.stop_gain:.1f} % on both pools (stop rule)"
            open(f"{P}/STOPPED", "w").write(msg + "\n"); log("STOPPED: " + msg); return
    log("GRID326 DONE " + ",".join(str(r["round"]) for r in rounds))


def main_table():
    print("| round | tensors | HL cx vs shipped [90 % CI] | HL xc vs shipped [90 % CI] | marginal cx | marginal xc | guard cx / xc (> 1.5x docs) | peak GiB | train / rq / read s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for l in open(f"{P}/rounds.jsonl"):
        r = json.loads(l); b, p = r["vs_base"], r["vs_prev"]
        print(f"| {r['round']} | {' '.join(r['tags'])} | {b['cxA']['hl']:.4f} [{b['cxA']['ci'][0]:.4f}, {b['cxA']['ci'][1]:.4f}] | {b['xcA']['hl']:.4f} [{b['xcA']['ci'][0]:.4f}, "
              f"{b['xcA']['ci'][1]:.4f}] | {p['cxA']['hl']:.4f} | {p['xcA']['hl']:.4f} | {int(b['cxA']['guard_fired'])} ({b['cxA']['gt1.5']}) / {int(b['xcA']['guard_fired'])} "
              f"({b['xcA']['gt1.5']}) | {r['peak_gib']} | {r['train_s']} / {r['requant_s']} / {r['read_s']} |")


if __name__ == "__main__":
    main_run() if a.cmd == "run" else main_table()
