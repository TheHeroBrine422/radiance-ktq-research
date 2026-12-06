#!/usr/bin/env python3
"""w296 absum.py RESDIR PREFIX BASE FIX [--json OUT] -- bench61 rows RESDIR/PREFIX-{BASE,FIX}-REST-PASS.jsonl (timed runs; warm-ups dropped):
per REST and unit (prefill at N tokens: prefill tok/s; decode / batch: server ms a decode step) the median per pass, FIX / BASE per pass
(prefill: tok/s ratio, above 1 = faster; steps: time ratio, below 1 = faster) and their mean."""
import glob, json, os, re, statistics, sys
R, P, B, F = sys.argv[1:5]
rows = {}
for f in glob.glob(os.path.join(R, f"{P}-*.jsonl")):
    m = re.match(rf"{re.escape(P)}-({re.escape(B)}|{re.escape(F)})-(.+)-(\w+)\.jsonl$", os.path.basename(f))
    if not m: continue
    b, rest, p = m.groups()
    for l in open(f):
        j = json.loads(l)
        if j.get("warmup"): continue
        k = j.get("kind")
        if k == "prefill": u, v = f"prefill {j.get('prompt_tokens') // 1000 * 1000 if j.get('prompt_tokens', 0) >= 1000 else j.get('prompt_tokens')}", j.get("prefill_tok_s")
        elif k in ("decode", "batch"): u, v = (f"decode ctx {j.get('ctx')}" if k == "decode" else f"batch {j.get('batch')}"), j.get("srv_ms_per_decode_step")
        else: continue
        if v: rows.setdefault((rest, u, p, b), []).append(v)
med = {k: statistics.median(v) for k, v in rows.items()}
out = []
print(f"| row | unit | {B} (passes) | {F} (passes) | {F} / {B} (passes; mean) |\n|---|---|---|---|---|")
for rest, u in sorted({k[:2] for k in med}):
    ps = sorted(p for p in {k[2] for k in med if k[:2] == (rest, u)} if (rest, u, p, B) in med and (rest, u, p, F) in med)   # passes with both
    if not ps: continue
    vb = [med[(rest, u, p, B)] for p in ps]; vf = [med[(rest, u, p, F)] for p in ps]
    r = [vf[i] / vb[i] for i in range(len(ps))]
    out.append({"row": rest, "unit": u, "base": vb, "fix": vf, "ratio": r})
    print(f"| {rest} | {u} | {' / '.join(f'{x:.2f}' for x in vb)} | {' / '.join(f'{x:.2f}' for x in vf)} | "
          f"{', '.join(f'{x:.3f}' for x in r)}; **x{statistics.mean(r):.3f}** |")
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
