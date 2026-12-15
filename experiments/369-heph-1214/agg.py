#!/usr/bin/env python3
"""agg.py OUTDIR -- markdown tables of w379 phase 1 (grid_fit.py jsonl): per K, means over matrices with a 90 % bootstrap CI over experts
(layer, expert resampled; seed 0), split by matrix and by layer; miss rate by source magnitude; encode cost."""
import glob, json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")) for l in open(f)]
Ks = sorted({r["K"] for r in rows}); mats = ["w1", "w3", "w2"]
rng = np.random.default_rng(0)


def boot(vals_by_expert, B=2000):
    keys = list(vals_by_expert); v = np.array([np.mean(vals_by_expert[k]) for k in keys])
    if len(v) < 2: return float(v.mean()), float("nan"), float("nan")
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def fmt(m, lo, hi, p=4): return f"{m:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


print(f"{len(rows)} matrix x K results, {len({(r['layer'], r['e']) for r in rows})} experts, layers {sorted({r['layer'] for r in rows})}\n")
print("## All matrices (mean over experts of the per-expert matrix mean; 90 % bootstrap CI over experts)\n")
print("| K | bpw | exact share | miss distance (atoms) | dist 1 / 2 / 3+ of misses | sign flips of misses | rel_z (h=1) | rel_w | tail-biting gap | us / weight |")
print("|---|---|---|---|---|---|---|---|---|---|")
for K in Ks:
    R = [r for r in rows if r["K"] == K]
    def by(f):
        d = defaultdict(list)
        for r in R: d[(r["layer"], r["e"])].append(f(r))
        return d
    h = np.mean([[r["miss_dist_hist"]["1"], r["miss_dist_hist"]["2"], r["miss_dist_hist"]["3"] + r["miss_dist_hist"]["4+"]] for r in R], 0)
    print(f"| {K:g} | {np.mean([r['bpw'] for r in R]):.3f} | {fmt(*boot(by(lambda r: r['frac_exact'])))} | {np.mean([r['miss_dist_mean'] for r in R]):.3f} | "
          f"{h[0]:.3f} / {h[1]:.3f} / {h[2]:.4f} | {np.mean([r['miss_sign_flip'] for r in R]):.4f} | {fmt(*boot(by(lambda r: r['rel_z'])))} | "
          f"{fmt(*boot(by(lambda r: r['rel_w'])))} | {np.mean([r['tb_gap_rel'] for r in R]):.3f} | {np.mean([r['us_per_weight'] for r in R]):.2f} |")
print("\n## By matrix (exact share / rel_w)\n")
print("| K | " + " | ".join(mats) + " |"); print("|---|" + "---|" * len(mats))
for K in Ks:
    cells = []
    for m in mats:
        R = [r for r in rows if r["K"] == K and r["mat"] == m]
        cells.append(f"{np.mean([r['frac_exact'] for r in R]):.4f} / {np.mean([r['rel_w'] for r in R]):.4f}" if R else "-")
    print(f"| {K:g} | " + " | ".join(cells) + " |")
Ls = sorted({r["layer"] for r in rows})
print("\n## By layer (exact share, all matrices)\n")
print("| K | " + " | ".join(f"L{l}" for l in Ls) + " |"); print("|---|" + "---|" * len(Ls))
for K in Ks:
    print(f"| {K:g} | " + " | ".join(f"{np.mean([r['frac_exact'] for r in rows if r['K'] == K and r['layer'] == l]):.4f}" for l in Ls) + " |")
mags = list(rows[0]["miss_by_mag"])
src = [r for r in rows if "src_mag_share" in r]
print("\n## Miss rate by source magnitude\n")
print("| K | " + " | ".join(f"|z|={m}" for m in mags) + " |"); print("|---|" + "---|" * len(mags))
print("| source share | " + " | ".join(f"{np.mean([r['src_mag_share'][m] for r in src]):.3f}" for m in mags) + " |")
for K in Ks:
    R = [r for r in rows if r["K"] == K]
    print(f"| {K:g} | " + " | ".join(f"{np.mean([r['miss_by_mag'][m][0] for r in R if r['miss_by_mag'][m][0] is not None]):.3f}" for m in mags) + " |")
print("\n## Exponent side info\n")
print(f"Huffman exponent cost mean {np.mean([r['exp']['huff_bpw'] for r in rows]):.4f} bpw (w1 {np.mean([r['exp']['huff_bpw'] for r in rows if r['mat'] == 'w1']):.4f}, "
      f"w2 {np.mean([r['exp']['huff_bpw'] for r in rows if r['mat'] == 'w2']):.4f}); delta 0 share {np.mean([r['exp']['frac_delta0'] for r in rows]):.3f}, |delta| <= 1 "
      f"{np.mean([r['exp']['frac_delta_pm1'] for r in rows]):.4f}; tail-biting infeasible sequences: {sum(r['bad_seq'] for r in rows)}")
tot = sum(r["enc_sec"] for r in rows); nw = sum(r["N"] * r["Kd"] for r in rows if r["K"] == Ks[0])
print(f"Encode CPU time total {tot / 3600:.2f} core-h for {nw / 1e6:.0f} M weights x {len(Ks)} K")
