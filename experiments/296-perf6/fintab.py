#!/usr/bin/env python3
"""w296 fintab.py RESDIR -- the before / after table of list-fin.txt (base d7ae507 vs fin2 b6048be, tags b-{base,fin2}-FILE-tpN-dfX-f{A,B}):
per file, TP and DFlash2 setting, the mean over passes A / B of each unit's median: ms a decode step (b1, b4), decode tok/s (b1 client, b4
aggregate), prefill tok/s (2k / 8k), fin2 / base, and TP2 / TP1 of each build."""
import glob, json, os, re, statistics, sys
R = sys.argv[1]
rows = {}
for f in glob.glob(os.path.join(R, "b-*-f[AB].jsonl")):
    m = re.match(r"b-(base|fin2)-(q\w+)-tp(\d)-df(on|off)-f([AB])\.jsonl$", os.path.basename(f))
    if not m: continue
    b, q, tp, df, p = m.groups()
    u = {}
    for l in open(f):
        j = json.loads(l)
        if j.get("warmup"): continue
        if j["kind"] == "prefill": u.setdefault("pf" + j["ctx"], []).append(j["prefill_tok_s"])
        elif j["kind"] == "decode": u.setdefault("s1", []).append(j["srv_ms_per_decode_step"]); u.setdefault("t1", []).append(j["client_tok_s"])
        elif j["kind"] == "batch": u.setdefault("s4", []).append(j["srv_ms_per_decode_step"]); u.setdefault("t4", []).append(j["agg_tok_s"])
    for k, v in u.items(): rows.setdefault((q, tp, df, b, k), []).append(statistics.median(v))
M = {k: sum(v) / len(v) for k, v in rows.items()}
N = {k: len(v) for k, v in rows.items()}
name = {"q2": "2.00", "q25": "2.50", "q4": "4.00"}
print("| file | TP | DFlash2 | step b1 ms base -> after | b1 tok/s | step b4 ms | b4 agg tok/s | prefill 2k / 8k tok/s | passes |")
print("|---|---|---|---|---|---|---|---|---|")
for q in ("q2", "q25", "q4"):
    for tp in ("2", "1"):
        for df in ("off", "on"):
            g = lambda b, k: M.get((q, tp, df, b, k))
            if g("base", "s1") is None or g("fin2", "s1") is None: continue
            s = f"| {name[q]} | {tp} | {df} | {g('base','s1'):.2f} -> {g('fin2','s1'):.2f} (x{g('fin2','s1') / g('base','s1'):.3f}) | "
            s += f"{g('base','t1'):.1f} -> {g('fin2','t1'):.1f} | {g('base','s4'):.2f} -> {g('fin2','s4'):.2f} (x{g('fin2','s4') / g('base','s4'):.3f}) | "
            s += f"{g('base','t4'):.0f} -> {g('fin2','t4'):.0f} | "
            if g("base", "pf2k"):
                s += f"{g('base','pf2k'):.0f} / {g('base','pf8k'):.0f} -> {g('fin2','pf2k'):.0f} / {g('fin2','pf8k'):.0f} | "
            else:
                s += "- | "
            s += f"{N.get((q, tp, df, 'fin2', 's1'), 0)} |"
            print(s)
print()
print("TP2 / TP1 step (b1, b4): base -> after")
for q in ("q2", "q4"):
    for df in ("off", "on"):
        r = []
        for b in ("base", "fin2"):
            a, t = M.get((q, "2", df, b, "s1")), M.get((q, "1", df, b, "s1"))
            a4, t4 = M.get((q, "2", df, b, "s4")), M.get((q, "1", df, b, "s4"))
            if a and t: r.append(f"{b} x{a / t:.3f} / x{a4 / t4:.3f}")
        if r: print(f"  {name[q]} DFlash2 {df}: " + "; ".join(r))
