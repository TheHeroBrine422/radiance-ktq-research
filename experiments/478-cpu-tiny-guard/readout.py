# SPDX-License-Identifier: GPL-3.0-or-later
"""readout.py RESULTS.jsonl.gz: PREREG.md's read-out with every arm paired to base by seed: dKL (ratio of means), 2 SE of
the per-seed ratios, the reject rule (dKL - 2 SE > 0 and dKL > T) at T = 0.5 % and at the smallest T that keeps every
known-good change, and how often n seeds (drawn from the measured ones, against base on the same seeds) reject.
readout.py RESULTS [MAXSEED]: only seeds <= MAXSEED. An arm is compared on the seeds it shares with base."""
import sys, gzip, json
import numpy as np
D = {}
for line in gzip.open(sys.argv[1], "rt"):
    r = json.loads(line)
    for var, kl in r["kl"].items():
        name = r["arm"] if var == "main" else (var if r["arm"] == "base" else f"{r['arm']}:{var}")
        if len(sys.argv) > 2 and r["seed"] > int(sys.argv[2]): continue
        D.setdefault((r["K"], name), {})[r["seed"]] = float(np.mean(kl))
KNOWN_GOOD = ("norefit", "beta0.5")
rng = np.random.default_rng(0)
for K in sorted({k for k, _ in D}, key=float):
    if (K, "base") not in D: continue
    base = D[(K, "base")]; seeds = sorted(base); b = np.array([base[s] for s in seeds])
    pairs = {n: tuple(np.array([x[s] for s in sorted(set(d) & set(base))]) for x in (d, base)) for (k, n), d in D.items() if k == K and n != "base"}
    st = {n: (a.sum() / c.sum() - 1, np.std(a / c, ddof=1) / np.sqrt(len(a)), np.std(a / c, ddof=1), np.corrcoef(a, c)[0, 1], int((a > c).sum()), len(a)) for n, (a, c) in pairs.items()}
    Tfit = max([0.005] + [st[n][0] for n in KNOWN_GOOD if n in st])
    print(f"\n## K {K}: {len(seeds)} seeds, base KL {b.mean():.5f}, base seed SD {100 * b.std(ddof=1) / b.mean():.2f} %; fitted T = {100 * Tfit:.2f} %\n")
    print("| arm | dKL % | 2 SE paired | SD of per-seed ratio % | seeds worse than base | corr. with base over seeds | reject at T 0.5 | reject at fitted T |\n|---|---|---|---|---|---|---|---|")
    for n, (d, se, sd, c, w, ns_) in sorted(st.items(), key=lambda x: x[1][0]):
        rej = lambda T: "yes" if d - 2 * se > 0 and d > T + 1e-12 else "no"
        print(f"| {n} | {100 * d:+.2f} | {200 * se:.2f} | {100 * sd:.2f} | {w}/{ns_} | {c:+.2f} | {rej(0.005)} | {rej(Tfit)} |")
    print(f"\nShare of draws rejected (n seeds, same seeds on base; 2 SE from the drawn seeds):\n")
    ns = (2, 4, 8, 16); Ts = (0.005, 0.02, 0.05)
    print("| arm | " + " | ".join(f"T {100 * T:g} %, n {n}" for T in Ts for n in ns) + " |\n|" + "---|" * (1 + len(ns) * len(Ts)))
    for n, (a, c) in sorted(pairs.items(), key=lambda x: st[x[0]][0]):
        cells = []
        for T in Ts:
            for m in ns:
                i = rng.integers(0, len(a), (4000, m)); r = a[i] / c[i]
                d = a[i].sum(1) / c[i].sum(1) - 1; se = r.std(1, ddof=1) / np.sqrt(m)
                cells.append(f"{np.mean((d - 2 * se > 0) & (d > T)):.2f}")
        print(f"| {n} | " + " | ".join(cells) + " |")
    print("\nNull check (two disjoint halves of base's seeds as 'idea' and 'base'): share rejected at T 0.5 %, unpaired 2 SE:")
    for m in [m for m in (4, 8) if 2 * m <= len(seeds)]:
        hit = 0
        for _ in range(4000):
            p = rng.permutation(len(seeds)); x, y = b[p[:m]], b[p[m:2 * m]]
            d = x.mean() / y.mean() - 1; se = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / m) / y.mean()
            hit += d - 2 * se > 0 and d > 0.005
        print(f"  n {m}: {hit / 4000:.3f}")
