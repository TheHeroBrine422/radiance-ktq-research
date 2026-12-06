#!/usr/bin/env python3
"""w296 fin.py RESDIR -- the final A/B (list-fin.txt): per file / TP / DFlash2 and unit, base and fin (the branch head) medians of each
pass, the per-pass ratios fin / base and their mean (step: lower = faster; prefill tok/s: higher = faster)"""
import sys, json, glob, os, statistics as st, collections
R = sys.argv[1]
v = collections.defaultdict(dict)
for f in glob.glob(os.path.join(R, "f-*.jsonl")):
    b, fl, tp, df, p = os.path.basename(f)[2:-6].split("-")
    rows = [json.loads(l) for l in open(f) if l.strip()]
    for kind in ("decode", "batch", "prefill"):
        keys = {(r.get("ctx"), r.get("batch")) for r in rows if r.get("kind") == kind}
        for key in keys:
            rr = [r for r in rows if r.get("kind") == kind and (r.get("ctx"), r.get("batch")) == key and not r.get("warmup")]
            x = [r.get("prefill_tok_s") for r in rr] if kind == "prefill" else [r.get("srv_ms_per_decode_step") for r in rr]
            x = [y for y in x if y]
            if x:
                unit = {"decode": "decode b1", "batch": f"batch {key[1]}", "prefill": f"prefill {key[0]}"}[kind]
                v[(fl, tp, df, unit)][(b, p)] = st.median(x)
print("| file | TP | DFlash2 | unit | base (pass 1 / 2) | fin (pass 1 / 2) | fin / base |")
print("|---|---|---|---|---|---|---|")
for k in sorted(v):
    d = v[k]
    rs = [d[("fin", p)] / d[("base", p)] for p in ("1", "2") if ("fin", p) in d and ("base", p) in d]
    if not rs: continue
    f2 = lambda b: " / ".join(f"{d[(b, p)]:.2f}" if (b, p) in d else "-" for p in ("1", "2"))
    print(f"| {k[0]} | {k[1][2:]} | {k[2]} | {k[3]} | {f2('base')} | {f2('fin')} | {', '.join(f'{r:.3f}' for r in rs)}; **x{sum(rs) / len(rs):.3f}** |")
