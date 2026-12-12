#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana357.py screen | final | bench | table (w357, INDEX #345; box2 CPU) -- the pre-registered decisions of RULES.md §2-§3 and the tables.

screen  once every grid cell has runs/<cell>/S50.json: per cell the step-50 / step-0 ratios of the train-side monitors (fixed eval = w344's 64 monitor docs, the
        40-doc chat monitor; LC-A 4k report only), spike skips, clip-doc events. Rule: a cell is a CLEAR FAILURE if it aborted, or chatmon x > 1.10, or fixed eval
        x >= 1.00 (no gain at step 50). The others rank by the fixed-eval ratio (lower = better); the best 3 go on (sel/<cell>.go), the rest stop (sel/<cell>.drop);
        every cell gets sel/<cell>.decided (the queue's gate). No survivor -> sel/NONE (STOP for the lead).
final   once the 6 full runs (top 3 x plan seeds 1000 / 1001) have their reads: paired reads vs shipped (HL ratio of the doc KL sums, 90 % doc-bootstrap CI, mean
        log ratio + CI, the common-1210 abs-floor tail, w323's guard) and seed 1001 vs 1000. Best cell: chat-safe in both seeds (LC-A HL vs shipped <= 1.10) and
        the lowest mean over the two seeds of the F2-CX A HL vs shipped -> best.json (bench gate). No chat-safe cell -> STOP for the lead (no best.json).
bench   the early benchmark: best cell (seed 1000) vs HEAL (shipped -> scales-only heal, same rows / order). FTR WINS iff F2-CX A HL(FTR / HEAL) <= 0.985 with CI
        upper < 1, F2-XC A HL < 1, and LC-A not worse beyond the null band (the whole-panel mean log ratio's 90 % CI not entirely above 0: LC is judged on the
        panel mean, per-doc LC moves are inside the re-encode seed band, w345 X1). Card-h per arm (trainer wall x 2 cards + re-encode card-min).
table   ana/table.md: every run's monitors, reads, card-h (any time)."""
import glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "323-break-queue"))
import robust_paired as rp

W = os.environ.get("W357_ROOT", "/data/q27/w357"); A = f"{W}/ana"; SHIP = "/data/q27/w343/reads/base2.50"
GRID = [f"J{s}{w}" for s in "HML" for w in "LMH"]; SETS = ("f2cxA", "f2xcA", "lcA"); STEP = 50
CHAT_MAX, FE_MAX, CHAT_SAFE = 1.10, 1.00, 1.10
WIN_HL = 0.985


def jl(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def ts(): return subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()


def event(msg): open(f"{W}/events.log", "a").write(f"{ts()} {msg}\n")


def mon_ratio(path, step):
    by = {}
    for r in jl(path): by[r["step"]] = r["kl"]
    return (by[step] / by[0], by[0], by[step]) if 0 in by and step in by else (None, by.get(0), by.get(step))


def monitors(c, step):
    R = f"{W}/runs/{c}"
    fe = mon_ratio(f"{R}/fixed.jsonl", step); ch = mon_ratio(f"{R}/mon351-chatmon.jsonl", step); lc = mon_ratio(f"{R}/mon349-lcA4k.jsonl", step)
    sp = [r for r in jl(f"{R}/spike.jsonl") if r.get("skip") and r["step"] <= step]
    tr = [r for r in jl(f"{R}/train.jsonl") if r.get("what") == "main" and r["step"] <= step]
    return {"fe": fe[0], "fe_kl": fe[1:], "chat": ch[0], "chat_kl": ch[1:], "lcA4k": lc[0], "spike_skips": len(sp), "clip_doc": sum(r.get("clip_doc", 0) for r in tr),
            "clip_gnorm": sum(1 for r in tr if r.get("clip")), "rows": tr[-1]["rows"] if tr else None, "rows_per_step": (tr[-1]["rows"] / len(tr)) if tr else None,
            "aborted": os.path.exists(f"{R}/ABORT351.json") and json.load(open(f"{R}/ABORT351.json"))["step"] <= step}


def screen_rule(m):
    """the pre-registered step-50 rule: {cell: monitors} -> (ranked survivors, {cell: why failed})"""
    fail = {}
    for c, x in m.items():
        if x["aborted"]: fail[c] = "aborted by the chat monitor"
        elif x["chat"] is None or x["fe"] is None: fail[c] = "monitor missing at step 50"
        elif x["chat"] > CHAT_MAX: fail[c] = f"chatmon x{x['chat']:.3f} > {CHAT_MAX}"
        elif x["fe"] >= FE_MAX: fail[c] = f"fixed eval x{x['fe']:.4f} >= {FE_MAX}"
    ok = sorted((c for c in m if c not in fail), key=lambda c: m[c]["fe"])
    return ok, fail


def screen():
    if not all(os.path.exists(f"{W}/runs/{c}/S50.json") for c in GRID): print("screen: waiting for", [c for c in GRID if not os.path.exists(f"{W}/runs/{c}/S50.json")]); return 1
    m = {c: monitors(c, STEP) for c in GRID}; ok, fail = screen_rule(m); top = ok[:3]
    os.makedirs(f"{W}/sel", exist_ok=True); os.makedirs(A, exist_ok=True)
    json.dump({"monitors": m, "ranked": ok, "failed": fail, "top": top, "rule": f"fail: aborted / chatmon x > {CHAT_MAX} / fixed x >= {FE_MAX}; rank by fixed x; top 3"},
              open(f"{A}/screen.json", "w"), indent=1)
    os.makedirs(f"{W}/fin", exist_ok=True)
    for c in GRID:
        open(f"{W}/sel/{c}.{'go' if c in top else 'drop'}", "w").write(json.dumps(m[c]) + "\n")
        if c not in top:                                     # dropped: no full run, no seed twin, no reads (run357 settle())
            for r in (c, f"{c}-s1001"):
                os.makedirs(f"{W}/runs/{r}", exist_ok=True); open(f"{W}/runs/{r}/NOREAD", "w").write("dropped at the step-50 screen\n")
                open(f"{W}/fin/{r}", "w").write("dropped at the step-50 screen\n")
        open(f"{W}/sel/{c}.decided", "w").close()
    if not top: open(f"{W}/sel/NONE", "w").close()
    event("SCREEN step 50: " + "; ".join(f"{c} fe x{m[c]['fe']:.4f} chat x{m[c]['chat']:.3f}" if m[c]["fe"] is not None and m[c]["chat"] is not None else f"{c} n/a" for c in GRID)
          + f" -> top 3 {top}" + (f"; failed {fail}" if fail else "") + ("" if top else " -- NO SURVIVOR: STOP for the lead"))
    return 0


def docs(d, s):
    p = f"{d}/eval-{s}.json"
    if not os.path.exists(p): return None
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


def one(A_, B_):
    ks = sorted(set(A_) & set(B_))
    Av = np.array([A_[k][0] for k in ks]); Bv = np.array([B_[k][0] for k in ks]); N = np.array([A_[k][1] for k in ks], float)
    c = rp.compare(Av, Bv, N); fired, _ = rp.tail_guard(Av, Bv)
    r = Bv / Av; ma, mb = Av / N, Bv / N; med = float(np.median(ma))
    tail = [(int(k), round(float(x), 3), round(float(y - z), 5)) for k, x, y, z in zip(ks, r, mb, ma) if x >= 1.5 and (y - z) > 0.5 * med]
    lr = np.log(r); rng = np.random.default_rng(0); bs = np.array([lr[rng.integers(0, len(lr), len(lr))].mean() for _ in range(2000)])
    worst = sorted(zip(r, ks, mb - ma), reverse=True)[:5]
    return {"docs": len(ks), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "kl_a": float(Av.sum() / N.sum()), "kl_b": float(Bv.sum() / N.sum()),
            "better": int((Bv < Av).sum()), "worse": int((Bv > Av).sum()), "guard323": bool(fired), "tail1210": tail, "mean_log_ratio": float(lr.mean()),
            "mlr_ci": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "worst5_ratio_absdelta": [[int(k), round(float(x), 3), round(float(d), 5)] for x, k, d in worst]}


def pair(a_dir, b_dir):
    out = {}
    for s in SETS:
        A_, B_ = docs(a_dir, s), docs(b_dir, s); out[s] = None if A_ is None or B_ is None else one(A_, B_)
    return out


def fmt(v): return "pending" if v is None else f"HL {v['hl']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}], mlr {v['mean_log_ratio']:+.4f} [{v['mlr_ci'][0]:+.4f}, {v['mlr_ci'][1]:+.4f}], tail {len(v['tail1210'])}"


def card_h(c):
    w = jl(f"{W}/runs/{c}/wall357.jsonl")
    tr = sum(2 * r["hours"] for r in w if "hours" in r); rq = sum(r["requant_min"] for r in w if "requant_min" in r) / 60
    return {"train_card_h": round(tr, 2), "reencode_card_h": round(rq, 2), "total": round(tr + rq, 2)}


def final():
    top = json.load(open(f"{A}/screen.json"))["top"]
    have = lambda r: all(os.path.exists(f"{W}/reads/{r}/eval-{s}.json") for s in SETS)
    sel = [c for c in top if have(c) and have(f"{c}-s1001")]       # a top cell aborted in either plan seed (NOREAD) is not eligible
    runs = [c for c in sel] + [f"{c}-s1001" for c in sel]
    P = {r: pair(SHIP, f"{W}/reads/{r}") for r in runs}; T = {c: pair(f"{W}/reads/{c}", f"{W}/reads/{c}-s1001") for c in sel}
    safe = [c for c in sel if all(P[r]["lcA"]["hl"] <= CHAT_SAFE for r in (c, f"{c}-s1001"))]
    score = {c: float(np.mean([P[r]["f2cxA"]["hl"] for r in (c, f"{c}-s1001")])) for c in sel}
    best = min(safe, key=lambda c: score[c]) if safe else None
    json.dump({"top": top, "eligible": sel, "vs_shipped": P, "seed_twin": T, "chat_safe": safe, "score_f2cxA_mean_hl": score, "best": best, "card_h": {r: card_h(r) for r in runs}},
              open(f"{A}/final.json", "w"), indent=1)
    if best: json.dump({"best": best, "score": score[best]}, open(f"{W}/best.json", "w"))
    event("FINAL (grid top 3, two plan seeds, vs shipped): " + "; ".join(f"{r} F2-CX A {fmt(P[r]['f2cxA'])} | LC-A HL {P[r]['lcA']['hl']:.3f}" for r in runs)
          + f" -> best {best}" + ("" if best else " -- NO CHAT-SAFE CELL: STOP for the lead (no benchmark)"))
    return 0


def bench():
    b = json.load(open(f"{W}/best.json"))["best"]
    if not all(os.path.exists(f"{W}/reads/{r}/eval-{s}.json") for r in (b, "HEAL") for s in SETS): print("bench: reads pending"); return 1
    P = pair(f"{W}/reads/HEAL", f"{W}/reads/{b}"); cx, xc, lc = P["f2cxA"], P["f2xcA"], P["lcA"]
    win_cx = cx["hl"] <= WIN_HL and cx["ci"][1] < 1; win_xc = xc["hl"] < 1; ok_lc = not (lc["mlr_ci"][0] > 0)
    win = win_cx and win_xc and ok_lc
    res = {"ftr": b, "vs_heal": P, "vs_shipped": {"ftr": pair(SHIP, f"{W}/reads/{b}"), "heal": pair(SHIP, f"{W}/reads/HEAL")}, "card_h": {"ftr": card_h(b), "heal": card_h("HEAL")},
           "rule": {"f2cxA": win_cx, "f2xcA": win_xc, "lcA_not_worse": ok_lc, "ftr_wins": win}}
    json.dump(res, open(f"{A}/bench.json", "w"), indent=1)
    event(f"BENCH {b} (joint FTR 2M) vs HEAL (scales-only heal 2M): F2-CX A {fmt(cx)}; F2-XC A {fmt(xc)}; LC-A {fmt(lc)}; card-h FTR {res['card_h']['ftr']['total']} "
          f"vs HEAL {res['card_h']['heal']['total']} -> {'FTR WINS (pre-registered rule)' if win else 'FTR does NOT win (rule: ' + ', '.join(k for k, v in res['rule'].items() if k != 'ftr_wins' and not v) + ' failed)'}")
    return 0


def table():
    rows = ["| run | rows / step | fe x@50 | chat x@50 | lcA4k x@50 | spike skips | F2-CX A vs shipped | F2-XC A | LC-A | card-h |", "|---|---|---|---|---|---|---|---|---|---|"]
    for R in sorted(glob.glob(f"{W}/runs/*/spec357.json")):
        c = os.path.basename(os.path.dirname(R))
        if c.startswith("CHK") or c in ("BN",): continue
        m = monitors(c, STEP); p = pair(SHIP, f"{W}/reads/{c}") if os.path.isdir(f"{W}/reads/{c}") else {s: None for s in SETS}
        f = lambda x: "-" if x is None else f"{x:.4f}"
        rows.append(f"| {c} | {f(m['rows_per_step'])} | {f(m['fe'])} | {f(m['chat'])} | {f(m['lcA4k'])} | {m['spike_skips']} | " + " | ".join(
            "-" if p[s] is None else f"{p[s]['hl']:.4f} [{p[s]['ci'][0]:.4f}, {p[s]['ci'][1]:.4f}]" for s in SETS) + f" | {card_h(c)['total']} |")
    os.makedirs(A, exist_ok=True); open(f"{A}/table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows)); return 0


if __name__ == "__main__":
    sys.exit({"screen": screen, "final": final, "bench": bench, "table": table}[sys.argv[1]]())
