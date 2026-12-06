#!/usr/bin/env python3
"""w296 e2esum.py RESDIR FIX [--json OUT] -- e2e rows res/sp-BUILD-FILE-dfoff|dfon-PASS.jsonl (base against FIX): per file, DFlash2 setting and
unit (decode = batch 1 at ctx 0; batch2 = two concurrent streams) the server's ms per decode step (timed runs, warm-ups dropped; median per
pass), FIX / base per pass and their mean, tokens a step; plus the greedy texts' identity of pass A (res/*.greedy.json). w286's e2esum.py."""
import glob, json, os, re, statistics, sys
R, FIX = sys.argv[1], sys.argv[2]
BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "base"   # w296
rows = {}
for f in glob.glob(os.path.join(R, "sp-*.jsonl")):
    m = re.match(r"sp-(\w+?)-(q\w+)-(dfoff|dfon)-([AB])\.jsonl$", os.path.basename(f))
    if not m: continue
    b, q, df, p = m.groups()
    for line in open(f):
        j = json.loads(line)
        if j.get("warmup") or j.get("kind") not in ("decode", "batch"): continue
        u = "decode" if j["kind"] == "decode" else f"batch{j.get('batch')}"
        rows.setdefault((q, df, u, p, b), {"step": [], "ts": []})
        rows[(q, df, u, p, b)]["step"].append(j.get("srv_ms_per_decode_step") or float("nan"))
        rows[(q, df, u, p, b)]["ts"].append(j.get("srv_tokens_per_decode_step") or float("nan"))
med = {k: {x: statistics.median(v) for x, v in d.items()} for k, d in rows.items()}
out = []
print(f"| file | DFlash2 | unit | base ms a step (A / B) | {FIX} (A / B) | {FIX} / base (A, B; mean) | tokens a step base / {FIX} |")
print("|---|---|---|---|---|---|---|")
for q, df, u in sorted({k[:3] for k in med}):
    try:
        sb = [med[(q, df, u, p, BASE)]["step"] for p in "AB"]; sf = [med[(q, df, u, p, FIX)]["step"] for p in "AB"]
        tb = [med[(q, df, u, p, BASE)]["ts"] for p in "AB"]; tf = [med[(q, df, u, p, FIX)]["ts"] for p in "AB"]
    except KeyError:
        continue
    r = [sf[i] / sb[i] for i in range(2)]
    out.append({"file": q, "df": df, "unit": u, "base": sb, "fix": sf, "ratio": r, "tok_step_base": tb, "tok_step_fix": tf})
    print(f"| {q} | {df} | {u} | {sb[0]:.2f} / {sb[1]:.2f} | {sf[0]:.2f} / {sf[1]:.2f} | {r[0]:.3f}, {r[1]:.3f}; **x{sum(r) / 2:.3f}** | "
          f"{statistics.mean(tb):.2f} / {statistics.mean(tf):.2f} |")
same = []
for f in glob.glob(os.path.join(R, f"sp-{BASE}-*-A.greedy.json")):
    g = f.replace(f"sp-{BASE}-", f"sp-{FIX}-")
    if os.path.exists(g):
        same.append((os.path.basename(f), json.load(open(f)) == json.load(open(g))))
print("\ngreedy texts identical (pass A):", same)
if "--json" in sys.argv: json.dump({"rows": out, "greedy_same": same}, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
