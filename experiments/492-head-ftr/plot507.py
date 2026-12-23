#!/usr/bin/env python3
"""plot507.py RUNSDIR OUT.png TITLE ARM [ARM ...] (VM, matplotlib) -- curves of a grid in one figure.
Range tests (sched range): train KL of every step against the LR.  Other arms: curve-set KL (raw solid, averaged weights dashed) and train KL
(dotted, as a ratio to its first point) against rows seen, as a ratio to the arm's step-0 curve-set KL."""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, OUT, TITLE, *ARMS = sys.argv[1:]
cfg = {a: json.load(open(f"{R}/{a}/config.json")) for a in ARMS}
rng = [a for a in ARMS if cfg[a]["sched"] == "range"]; oth = [a for a in ARMS if a not in rng]
fig, axs = plt.subplots(1, (1 if rng else 0) + (1 if oth else 0), figsize=(7 * ((1 if rng else 0) + (1 if oth else 0)), 5), squeeze=False); ax = list(axs[0])
if rng:
    a0 = ax.pop(0)
    for a in rng:
        st = [json.loads(l) for l in open(f"{R}/{a}/steps.jsonl")]; k0 = st[0]["train_kl"]
        a0.plot([s["lr"] for s in st], [s["train_kl"] / k0 for s in st], label=f"{a} ({cfg[a]['opt']})")
    a0.set_xscale("log"); a0.set_xlabel("LR"); a0.set_ylabel("train KL (fresh rows) / first step"); a0.set_ylim(0.5, 3.2); a0.axhline(1, color="gray", lw=.5); a0.legend(); a0.set_title(TITLE + ": LR range tests")
if oth:
    a1 = ax.pop(0)
    for i, a in enumerate(oth):
        cv = [json.loads(l) for l in open(f"{R}/{a}/curve.jsonl")]; k0 = cv[0]["curve_raw"]["all"]; c = f"C{i % 10}"; x = [p["rows"] / 1e3 for p in cv]
        lab = f"{a}: {cfg[a]['opt']} lr {cfg[a]['lr']:g}" + (f" shrink {cfg[a]['shrink']:g}" if cfg[a].get("shrink") else "")
        a1.plot(x, [p["curve_raw"]["all"] / k0 for p in cv], color=c, label=lab); a1.plot(x, [p["curve_avg"]["all"] / k0 for p in cv], color=c, ls="--")
        a1.plot(x[1:], [p.get("train_kl", float("nan")) / cv[1].get("train_kl", 1) for p in cv[1:]], color=c, ls=":", lw=.8)
    a1.set_xlabel("rows seen (k)"); a1.set_ylabel("KL / step 0 (curve set)"); a1.axhline(1, color="gray", lw=.5); a1.legend(fontsize=7); a1.set_title(TITLE + ": solid raw, dashed averaged, dotted train")
fig.tight_layout(); fig.savefig(OUT, dpi=110); print("wrote", OUT)
