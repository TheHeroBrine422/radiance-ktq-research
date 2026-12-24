#!/usr/bin/env python3
"""gridplot507.py REPORT.json OUT.png (VM) -- end-of-run held-out KL / step 0 on the full curve set against LR, per optimizer: pooled (line) and
typical document (HL, markers with 95 % intervals), raw and averaged weights; plus the zoomed curves (subset reads) of the two lowest LRs."""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = json.load(open(sys.argv[1])); A = {"Adam": [("g0-a3e-6", 3e-6), ("g0-a1e-5", 1e-5), ("g0-a3e-5", 3e-5), ("g0-a1e-4", 1e-4)], "precond. SGD": [("g0-p0.01", .01), ("g0-p0.03", .03), ("g0-p0.1", .1), ("g0-p0.3", .3)]}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for i, (nm, arms) in enumerate(A.items()):
    a = ax[i]
    for w, c in (("last_raw", "C0"), ("last_avg", "C1")):
        x = [l for _, l in arms]; a.plot(x, [o[k][w]["pooled"] for k, _ in arms], "-", color=c, label=f"{w[5:]} pooled")
        y = [o[k][w]["hl"] for k, _ in arms]; e = [[y[j] - o[k][w]["hl_ci"][0] for j, (k, _) in enumerate(arms)], [o[k][w]["hl_ci"][1] - y[j] for j, (k, _) in enumerate(arms)]]
        a.errorbar(x, y, yerr=e, fmt="o", color=c, ms=4, capsize=3, label=f"{w[5:]} typical doc (HL, 95 %)")
    a.set_xscale("log"); a.set_yscale("log"); a.axhline(1, color="gray", lw=.6); a.set_xlabel("LR (constant after 10k-row warm-up)"); a.set_ylabel("held-out KL / start (full curve set, 105 docs)")
    a.set_title(f"{nm}: end of 0.3M rows"); a.legend(fontsize=7)
    ins = a.inset_axes([0.07, 0.45, 0.42, 0.35]); k0 = arms[0][0]
    for j, (k, _) in enumerate(arms[:2]):
        cv = [json.loads(l) for l in open(f"runs/{k}/curve.jsonl")]; c0 = cv[0]["curve_raw"]["all"]
        ins.plot([p["rows"] / 1e3 for p in cv], [p["curve_raw"]["all"] / c0 for p in cv], "-", color=f"C{j + 2}", label=k); ins.plot([p["rows"] / 1e3 for p in cv], [p["curve_avg"]["all"] / c0 for p in cv], "--", color=f"C{j + 2}")
    ins.axhline(1, color="gray", lw=.5); ins.set_ylim(0.995, 1.03); ins.tick_params(labelsize=6); ins.legend(fontsize=6); ins.set_title("two lowest LRs, subset, raw / avg", fontsize=7)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=110); print("wrote", sys.argv[2])
