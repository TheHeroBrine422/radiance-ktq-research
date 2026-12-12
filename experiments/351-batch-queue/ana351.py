#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana351.py [--events NAME] [--final CELL] [--seedpick] [--best] (w351, box2 CPU) -- the pre-registered reads and picks of RULES.md.

Always: monitor curves of every cell (fixed eval, chatmon, LC-A 4k vs the run's step 0, per 0.5M rows) -> ana/monitors.json + ana/curves.md; paired reads of
every read checkpoint (ana343.py: HL + 90 % doc-bootstrap CI, abs-floor tails, mean log ratio) vs shipped / ctl8k (V1.1 cells: vs V1.1 and shipped; seed cells:
vs their seed-1000 twin; G4: vs its source cell) -> ana/ana.json; LC-A turn slopes (turn343.py) vs shipped / ctl8k; the frontier table -> ana/frontier.md.
--events NAME   append NAME's verdict line (NAME = CELL-raw-1.4e+06 | CELL-2.84e+06) to /data/q27/w351/events.log
--final CELL    write ana/CELL.final (the cell's last read is in)
--seedpick      once all 9 grid cells have END351.json: seedpick.json (RULES.md: eligible = not aborted and chatmon x <= 1.10 at the end; lowest fixed-eval ratio)
--lcs           append the LCS-A lines (best two end cells vs shipped on the self-written LC panel's A half)
--best          once all 9 grid cells have ana/CELL.final: best.json (chat-safe = LC-A vs shipped HL <= 1.10 and CI upper <= 1.30; lowest F2-CX A HL)"""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
Q = "/data/q27"; W = os.environ.get("W351_ROOT", f"{Q}/w351"); A = f"{W}/ana"; ROWS = os.environ.get("W351_ROWS", f"{Q}/w343/rows")   # overrides: anatest351.sh only
REF = {"shipped": f"{Q}/w343/reads/base2.50", "ctl8k": f"{Q}/w343/reads/ctl8k", "V1.1": f"{Q}/w343/reads/v11"}
REFROWS = {"shipped": f"{ROWS}/w351-base-lcA.npz", "ctl8k": f"{ROWS}/ctl8k-lcA.npz", "V1.1": f"{ROWS}/w351-v11-lcA.npz"}
GRID = [f"B{i}{c}" for i in (1, 2, 3) for c in "LMH"]; CKS = ("raw-1.4e+06", "2.84e+06"); LAB = {"raw-1.4e+06": "1.4M (undecayed mid-snapshot)", "2.84e+06": "2.84M (end, one epoch)"}
PTS = (5e5, 1e6, 1.4e6, 2e6, 2.5e6, 2.84e6); END = 2.84e6
SETS = ("f2cxA", "f2xcA", "lcA")
os.makedirs(A, exist_ok=True)
arg = sys.argv[1:]


def jl(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def ts(): return subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()


def event(msg): open(f"{W}/events.log", "a").write(f"{ts()} {msg}\n")


cells = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{W}/runs/*/spec351.json"))
spec = {c: json.load(open(f"{W}/runs/{c}/spec351.json")) for c in cells}
end = {c: json.load(open(f"{W}/runs/{c}/END351.json")) for c in cells if os.path.exists(f"{W}/runs/{c}/END351.json")}


# ---- monitors
def curves(c):
    R = f"{W}/runs/{c}"; fx = jl(f"{R}/fixed.jsonl"); rows = {r["step"]: r["rows"] for r in fx}
    out = {}
    for nm, recs in (("fixed", fx), ("chatmon", jl(f"{R}/mon351-chatmon.jsonl")), ("lcA4k", jl(f"{R}/mon349-lcA4k.jsonl"))):
        by = {}
        for r in recs: by[r["step"]] = r["kl"]
        if 0 not in by: continue
        out[nm] = [{"step": s, "rows": rows.get(s), "kl": by[s], "ratio": by[s] / by[0]} for s in sorted(by)]
    return out


MON = {c: curves(c) for c in cells}
json.dump(MON, open(f"{A}/monitors.json", "w"), indent=1)


def at_rows(c, nm, r):
    """the monitor's ratio at the checkpoint of r rows (the first record with rows >= r - 1 %)"""
    for x in MON.get(c, {}).get(nm, []):
        if x["rows"] is not None and x["rows"] >= 0.99 * r: return x["ratio"]
    return None


def last(c, nm):
    v = MON.get(c, {}).get(nm, []); return v[-1]["ratio"] if v else None


with open(f"{A}/curves.md", "w") as f:
    f.write("# monitor ratios vs each run's step 0 (fixed eval / chatmon / LC-A 4k, report-only) per 0.5M rows\n\n| cell | K | lr | " +
            " | ".join(f"{x / 1e6:g}M" for x in PTS) + " | end |\n|---|---|---|" + "---|" * (len(PTS) + 1) + "\n")
    for c in cells:
        s = spec[c]; cols = []
        for r in PTS:
            v = [at_rows(c, nm, r) for nm in ("fixed", "chatmon", "lcA4k")]
            cols.append(" / ".join("–" if x is None else f"{x:.3f}" for x in v))
        f.write(f"| {c} | {s['K']} | {s['lr']:.3g} | " + " | ".join(cols) + f" | {end.get(c, {}).get('status', 'running')} |\n")

# ---- reads
pairs = []
reads = {os.path.basename(p): p for p in glob.glob(f"{W}/reads/*") if os.path.isdir(p)}
for c in cells:
    for ck in CKS:
        nm = f"{c}-{ck}"
        if nm not in reads: continue
        refs = ["shipped", "ctl8k"] if spec[c]["level"].find("v11") < 0 else ["V1.1", "shipped"]
        for r in refs: pairs.append({"name": f"{nm} vs {r}", "a": REF[r], "b": reads[nm], "sets": list(SETS)})
        tw = spec[c].get("twin") or spec[c].get("from")
        if tw and f"{tw}-{ck}" in reads: pairs.append({"name": f"{nm} vs {tw}", "a": reads[f"{tw}-{ck}"], "b": reads[nm], "sets": list(SETS)})
        if f"{nm}-lcs" in reads and "base-lcs" in reads:
            pairs.append({"name": f"{nm} vs shipped (LCS-A)", "a": reads["base-lcs"], "b": reads[f"{nm}-lcs"], "sets": ["lcsA"]})
json.dump(pairs, open(f"{A}/pairs351.json", "w"), indent=1)
subprocess.run([PY, os.path.join(HERE, "..", "343-ftr-long-context", "ana343.py"), f"{A}/pairs351.json", "--out", f"{A}/ana.json"],
               stdout=open(f"{A}/ana343.txt", "w"), stderr=subprocess.STDOUT)
RES = {r["name"]: r["sets"] for r in json.load(open(f"{A}/ana.json"))} if os.path.exists(f"{A}/ana.json") else {}
for c in cells:
    for ck in CKS:
        b = f"{ROWS}/w351-{c}-{ck}-lcA.npz"
        for r, ra in REFROWS.items():
            o = f"{A}/turn-{c}-{ck}-vs-{r}.json"
            if os.path.exists(b) and os.path.exists(ra) and not os.path.exists(o):
                z = subprocess.run([PY, os.path.join(HERE, "..", "343-ftr-long-context", "turn343.py"), ra, b], capture_output=True, text=True)
                if z.returncode == 0: open(o, "w").write(z.stdout)


def rd(nm, ref, s):
    v = RES.get(f"{nm} vs {ref}", {}).get(s)
    return v if isinstance(v, dict) and "hl" in v else None


def slope(c, ck, ref):
    o = f"{A}/turn-{c}-{ck}-vs-{ref}.json"
    return json.loads(open(o).read()) if os.path.exists(o) else None


def fmt(v): return "pending" if v is None else f"{v['hl']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] ({v['worse']}/{v['docs']} worse, tails {len(v['tail1210'])})"


def chat_safe(v): return v is not None and v["hl"] <= 1.10 and v["ci"][1] <= 1.30


def line(c, ck):
    nm = f"{c}-{ck}"; ref0 = "V1.1" if "v11" in spec[c]["level"] else "shipped"
    cx, xc, lc = (rd(nm, ref0, s) for s in SETS)
    t = f"{nm} [{LAB[ck]}] K {spec[c]['K']} lr {spec[c]['lr']:.3g}{' seed ' + str(spec[c]['seed']) if spec[c]['seed'] != 1000 else ''}: vs {ref0} F2-CX A {fmt(cx)}, F2-XC A {fmt(xc)}, LC-A {fmt(lc)}"
    if lc is not None: t += f" -> {'chat-safe' if chat_safe(lc) else 'NOT chat-safe'}"
    if lc and lc["tail1210"]: t += "; LC tails (doc, ratio, +abs) " + ", ".join(f"{d}: x{r}, +{x}" for d, r, x in lc["tail1210"][:4])
    if cx and cx["tail1210"]: t += "; F2-CX tails " + ", ".join(f"{d}: x{r}, +{x}" for d, r, x in cx["tail1210"][:3])
    for r in ("ctl8k", "shipped", spec[c].get("twin"), spec[c].get("from")):
        if not r or r == ref0: continue
        e = [rd(nm, r, s) for s in SETS]
        if any(e): t += f"; vs {r}: " + ", ".join(f"{s} {v['hl']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]" for s, v in zip(SETS, e) if v)
    for r in ("shipped", "ctl8k", "V1.1"):
        z = slope(c, ck, r)
        if z: t += f"; LC turn slope vs {r} {z['slope_per_turn']:+.4f} [{z['slope_ci90'][0]:+.4f}, {z['slope_ci90'][1]:+.4f}]"
    rows = 1.4e6 if ck == "raw-1.4e+06" else END
    m = [at_rows(c, k, rows) for k in ("fixed", "chatmon", "lcA4k")]
    t += "; monitors x step 0 (fixed / chatmon / LC-A 4k) " + " / ".join("–" if x is None else f"{x:.3f}" for x in m)
    return t


# ---- frontier
def best_at(ck, pool):
    """RULES.md: among chat-safe cells read at ck, the lowest F2-CX A HL vs shipped; else the lowest LC-A HL (flagged)"""
    got = [(c, rd(f"{c}-{ck}", "shipped", "f2cxA"), rd(f"{c}-{ck}", "shipped", "lcA"), rd(f"{c}-{ck}", "shipped", "f2xcA")) for c in pool]
    got = [g for g in got if g[1] and g[2]]
    if not got: return None
    safe = [g for g in got if chat_safe(g[2])]
    if safe:
        c, cx, lc, xc = min(safe, key=lambda g: g[1]["hl"]); flag = "" if xc and xc["hl"] <= 1.00 else " (F2-XC A confirm > 1.00: flagged)"
        return {"cell": c, "flag": flag.strip(), "f2cxA": cx["hl"], "lcA": lc["hl"], "f2xcA": xc["hl"] if xc else None, "n": len(got)}
    c, cx, lc, xc = min(got, key=lambda g: g[2]["hl"])
    return {"cell": c, "flag": "no chat-safe cell", "f2cxA": cx["hl"], "lcA": lc["hl"], "f2xcA": xc["hl"] if xc else None, "n": len(got)}


def best_1m(pool):
    ok = [(c, at_rows(c, "fixed", 1e6)) for c in pool if (at_rows(c, "chatmon", 1e6) or 9) <= 1.10 and at_rows(c, "fixed", 1e6) is not None]
    return min(ok, key=lambda g: g[1]) if ok else None


gridc = [c for c in GRID if c in spec]
with open(f"{A}/frontier.md", "w") as f:
    f.write(f"# w351 frontier ({ts()})\n\nBest grid cell per checkpoint (RULES.md); 1M = train monitors only (fixed-eval ratio among chatmon <= 1.10), 1.4M = undecayed mid-snapshot of the 2.84M cosine run, 2.84M = end (one epoch).\n\n")
    b1 = best_1m(gridc); f.write(f"- **1M (monitors only):** {b1[0] + f' fixed-eval x{b1[1]:.3f}' if b1 else 'pending'}\n")
    for ck in CKS:
        b = best_at(ck, gridc)
        f.write(f"- **{LAB[ck]}:** " + ("pending" if not b else f"{b['cell']} (of {b['n']} read): F2-CX A {b['f2cxA']:.4f}, F2-XC A {'–' if b['f2xcA'] is None else format(b['f2xcA'], '.4f')}, LC-A {b['lcA']:.4f} vs shipped {b['flag']}") + "\n")
    f.write("\n## every read\n\n")
    for c in cells:
        for ck in CKS:
            if f"{c}-{ck}" in reads: f.write(f"- {line(c, ck)}\n")

# ---- actions
if "--events" in arg:
    nm = arg[arg.index("--events") + 1]; c, ck = nm.split("-", 1); event(line(c, ck))
if "--lcs" in arg:
    for k, v in sorted(RES.items()):
        if k.endswith("(LCS-A)") and isinstance(v.get("lcsA"), dict) and "hl" in v["lcsA"]:
            z = v["lcsA"]; event(f"LCS-A (self-written LC panel) {k}: HL {z['hl']:.4f} [{z['ci'][0]:.4f}, {z['ci'][1]:.4f}] ({z['worse']}/{z['docs']} worse), mean log ratio "
                                 f"{z['mean_log_ratio']:+.4f} [{z['mlr_ci'][0]:+.4f}, {z['mlr_ci'][1]:+.4f}], tails " + (", ".join(f"{d}: x{r}, +{x}" for d, r, x in z["tail1210"][:4]) or "none"))
if "--final" in arg:
    c = arg[arg.index("--final") + 1]; open(f"{A}/{c}.final", "w").write("read\n")
if "--seedpick" in arg and not os.path.exists(f"{W}/seedpick.json") and all(c in end for c in GRID):
    alive = [c for c in GRID if end[c]["status"] == "done"]
    el = [c for c in alive if (at_rows(c, "chatmon", END) or 9) <= 1.10 and at_rows(c, "fixed", END) is not None]
    pick = sorted(el, key=lambda c: at_rows(c, "fixed", END))[:2]; how = f"{len(el)} eligible"
    for c in sorted(alive, key=lambda c: at_rows(c, "chatmon", END) or 9):
        if len(pick) < 2 and c not in pick: pick.append(c); how += f", filled {c} by chatmon"
    for c in sorted([c for c in GRID if c not in pick], key=lambda c: last(c, "fixed") or 9):
        if len(pick) < 2: pick.append(c); how += f", filled {c} by the last fixed eval"
    z = {"cells": pick, "how": how, "fixed_end": {c: at_rows(c, "fixed", END) for c in GRID}, "chatmon_end": {c: at_rows(c, "chatmon", END) for c in GRID},
         "status": {c: end[c]["status"] for c in GRID}}
    json.dump(z, open(f"{W}/seedpick.json", "w"), indent=1)
    event(f"SEEDPICK (train monitors at the end, 2.84M): seed 1001 for {pick[0]} -> S1, {pick[1]} -> S2 ({how}); fixed-eval x step 0 at the end: "
          + ", ".join(f"{c} {z['fixed_end'][c]:.3f}" if z["fixed_end"][c] else f"{c} –" for c in GRID) + "; chatmon: "
          + ", ".join(f"{c} {z['chatmon_end'][c]:.3f}" if z["chatmon_end"][c] else f"{c} {z['status'][c]}" for c in GRID))
if "--best" in arg and not os.path.exists(f"{W}/best.json") and all(os.path.exists(f"{A}/{c}.final") for c in GRID):
    b4 = best_at("2.84e+06", GRID); b2 = best_at("raw-1.4e+06", GRID)
    if b4 is None: event("BEST: no grid cell has an end (2.84M) read (all aborted?) -- stage 4 stays gated; lead decides"); sys.exit(0)
    got = [(c, rd(f"{c}-2.84e+06", "shipped", "f2cxA"), rd(f"{c}-2.84e+06", "shipped", "lcA")) for c in GRID]
    got = [g for g in got if g[1] and g[2]]
    rank = sorted([g for g in got if chat_safe(g[2])], key=lambda g: g[1]["hl"]) + sorted([g for g in got if not chat_safe(g[2])], key=lambda g: g[2]["hl"])
    z = {"best_end": b4["cell"], "top2": [g[0] for g in rank[:2]], "at_end": b4, "at_mid": b2, "spec": spec[b4["cell"]]}
    json.dump(z, open(f"{W}/best.json", "w"), indent=1)
    event(f"BEST grid cell at the end (2.84M): {b4['cell']} (K {spec[b4['cell']]['K']}, lr {spec[b4['cell']]['lr']:.3g}) F2-CX A {b4['f2cxA']:.4f}, F2-XC A {'–' if b4['f2xcA'] is None else format(b4['f2xcA'], '.4f')}, LC-A {b4['lcA']:.4f} vs shipped"
          + (f" [{b4['flag']}]" if b4["flag"] else "") + (f"; at 1.4M: {b2['cell']}" if b2 else "") + f"; best two for LCS-A: {', '.join(z['top2'])} -> stage 4 (G4, V11h, V11x1, LCS-A reads) released")
