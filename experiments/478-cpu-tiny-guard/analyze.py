# SPDX-License-Identifier: GPL-3.0-or-later
"""analyze.py RES_DIR: per model and rate, every arm / variant against base: dKL (mean over seeds), 2 standard errors from
the seed spread (paired by seed for post-encode variants of the same codes), a document bootstrap, and the smallest
change resolved at 2 sigma for 8 / 16 / 32 seeds."""
import sys, os, json, glob
import numpy as np
res = sys.argv[1]
def load(model):
    D = {}
    for f in glob.glob(f"{res}/{model}/*.json"):
        r = json.load(open(f))
        for var, kl in r["kl"].items():
            name = r["arm"] if var == "main" else (var if r["arm"] == "base" else f"{r['arm']}:{var}")
            D.setdefault((r["K"], name), {})[r["seed"]] = np.array(kl)
    return D
rng = np.random.default_rng(0)
for model in sorted(os.listdir(res)):
    D = load(model)
    for K in sorted({k for k, _ in D}, key=float):
        if (K, "base") not in D: continue
        base = D[(K, "base")]
        print(f"\n## {model}, K {K}: base KL {np.mean([v.mean() for v in base.values()]):.5f} nats, {len(base)} seeds, seed SD {100*np.std([v.mean() for v in base.values()], ddof=1) / np.mean([v.mean() for v in base.values()]) if len(base) > 1 else float('nan'):.2f} %\n")
        print("| arm | seeds | dKL % | 2 SE (seeds) | doc bootstrap 95 % | seed SD % | resolved at 2 SE, n = 8 / 16 / 32 |\n|---|---|---|---|---|---|---|")
        for (k, name), d in sorted(D.items()):
            if k != K or name == "base": continue
            seeds = sorted(set(d) & set(base))
            if not seeds: continue
            paired = name in ("noswj", "scale105") or name.startswith("beta")     # the same codes as base, seed by seed
            a = np.array([d[s].mean() for s in seeds]); b = np.array([base[s].mean() for s in seeds])
            if paired:
                r = a / b - 1; dk = a.sum() / b.sum() - 1; sd = np.std(r, ddof=1) if len(r) > 1 else np.nan
                se = sd / np.sqrt(len(r)); res_n = [2 * sd / np.sqrt(n) for n in (8, 16, 32)]
            else:
                ball = np.array([v.mean() for v in base.values()]); dk = a.mean() / ball.mean() - 1
                va = np.var(a, ddof=1) if len(a) > 1 else np.nan; vb = np.var(ball, ddof=1) if len(ball) > 1 else np.nan
                se = np.sqrt(va / len(a) + vb / len(ball)) / ball.mean(); sd = np.sqrt(va) / a.mean()
                res_n = [2 * np.sqrt((va + vb) / n) / ball.mean() for n in (8, 16, 32)]
            pa = np.mean([d[s] for s in seeds], 0); pb = np.mean([base[s] for s in seeds], 0)
            idx = rng.integers(0, len(pa), (4000, len(pa)))
            boot = pa[idx].sum(1) / pb[idx].sum(1) - 1
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"| {name}{' (paired)' if paired else ''} | {len(seeds)} | {100*dk:+.2f} | {200*se:.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | {100*sd:.2f} | " +
                  " / ".join(f"{100*x:.2f}" for x in res_n) + " |")
