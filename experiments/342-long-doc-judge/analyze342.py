#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze342.py MANIFEST.jsonl NAME=EVAL.json ... [--base NAME] (VM) -- w342: LD-A reads (ev342.py per-document files, docs = [{i, tokens, rows, kl_sum}], i = document index in the golden's order = manifest order sorted by xg_id)
  - absolute scored KL per arm (row-weighted, 90 % document-bootstrap CI, 4000 resamples), per-document median / p90, share of the KL mass in the 5 heaviest documents, documents above 3x the mean, per-cell scored KL;
  - paired per-document Hodges-Lehmann ratio of every arm vs --base (default the first), 90 % document-bootstrap CI, ratio of means, worse / better, > 1.5x / > 2x, #274 tail guard (robust_paired.py as w323); per cell: ratio of means and
    HL (descriptive, 2-8 documents a cell).  Reads only the files named (LD half A: the A list is the only index that exists)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_paired as R
args = [x for x in sys.argv[1:] if not x.startswith("--")]; base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else None
if base: args = [x for x in args if x != base]
man = sorted((json.loads(l) for l in open(args[0])), key=lambda m: m["xg_id"]); arms = [x.split("=", 1) for x in args[1:]]
D = {}
for n, p in arms:
    d = json.load(open(p)); D[n] = {x["i"]: (x["kl_sum"], x["rows"]) for x in d["docs"] if x["rows"] > 0}
base = base or arms[0][0]
rng = np.random.default_rng(342)


def absolute(n):
    ids = sorted(D[n]); k = np.array([D[n][i][0] for i in ids]); r = np.array([D[n][i][1] for i in ids], float); mean = k.sum() / r.sum()
    idx = rng.integers(0, len(ids), (4000, len(ids))); bs = k[idx].sum(1) / r[idx].sum(1); dm = k / r; o = np.argsort(-k)
    return {"docs": len(ids), "rows": int(r.sum()), "mean": mean, "ci": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "med": float(np.median(dm)), "p90": float(np.percentile(dm, 90)), "top5": float(k[o[:5]].sum() / k.sum()),
            "gt3x": int((dm > 3 * mean).sum()), "ids": ids, "heavy": [ids[j] for j in o[:3]]}


A = {n: absolute(n) for n in D}
print("### absolute scored KL on LD-A (row-weighted; 90 % document-bootstrap CI)\n")
print("| arm | docs | scored rows | mean scored KL | 90 % CI | doc-mean median / p90 | top-5 docs' share of mass | docs > 3x mean |\n|---|---|---|---|---|---|---|---|")
for n in D: a = A[n]; print(f"| {n} | {a['docs']} | {a['rows']:,} | **{a['mean']:.5f}** | {a['ci'][0]:.5f}-{a['ci'][1]:.5f} | {a['med']:.4f} / {a['p90']:.4f} | {100 * a['top5']:.0f} % | {a['gt3x']} |")
cells = sorted({m["cell"] for m in man}); cell_of = {i: man[i]["cell"] for i in range(len(man))}
print("\n### scored KL per cell (row-weighted mean; docs in LD-A)\n")
print("| arm | " + " | ".join(f"{c} ({sum(1 for i in A[base]['ids'] if cell_of[i] == c)})" for c in cells) + " |\n|---|" + "---|" * len(cells))
for n in D:
    row = []
    for c in cells:
        ids = [i for i in A[n]["ids"] if cell_of[i] == c]; k = sum(D[n][i][0] for i in ids); r = sum(D[n][i][1] for i in ids); row.append(f"{k / r:.5f}" if r else "-")
    print(f"| {n} | " + " | ".join(row) + " |")
print(f"\n### paired vs {base} (per-document Hodges-Lehmann ratio, 90 % document-bootstrap CI; < 1 = better than {base})\n")
print("| arm | docs | HL ratio [90 % CI] | ratio of means | worse / better | > 1.5x / > 2x | tail guard |\n|---|---|---|---|---|---|---|")
out = {}
for n in D:
    if n == base: continue
    ids = sorted(set(D[n]) & set(D[base])); a = np.array([D[base][i][0] for i in ids]); b = np.array([D[n][i][0] for i in ids]); nr = np.array([D[base][i][1] for i in ids], float)
    c = R.compare(a, b, nr, "hl", 0.90, 4000, 0); fired, g = R.tail_guard(a, b); gd = c["guard"]
    print(f"| {n} | {len(ids)} | **{c['ratio']:.3f}** [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] | {c['ratio_of_means']:.3f} | {gd['worse_docs']} / {gd['better_docs']} | {gd['blow_gt1.5']} / {gd['blow_gt2']} | {'FIRED' if fired else 'ok'} |")
    out[n] = {"hl": c, "guard_fired": fired, "guard": g}
    per = []
    for cname in cells:
        sel = [j for j, i in enumerate(ids) if cell_of[i] == cname]
        if len(sel) >= 2:
            cc = R.compare(a[sel], b[sel], nr[sel], "hl", 0.90, 2000, 0); per.append(f"{cname} ({len(sel)}): HL {cc['ratio']:.3f} [{cc['ci'][0]:.3f}, {cc['ci'][1]:.3f}], rom {cc['ratio_of_means']:.3f}")
    out[n]["per_cell"] = per
for n, v in out.items(): print(f"\n- {n} per cell (descriptive): " + "; ".join(v["per_cell"]))
json.dump({"abs": {n: {k: v for k, v in a.items() if k != "ids"} for n, a in A.items()}, "paired": out}, open("analysis342.json", "w"), indent=1, default=float)
