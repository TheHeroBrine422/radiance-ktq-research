#!/usr/bin/env python3
"""w333: K buckets per layer for per-expert K (v4 B17) under w264's usage model (kclasses.py's: loss = sum_e u_e 4^-K_e, equal
file bytes, K in [kmin, kmax], buckets = contiguous groups of the usage-sorted experts, K per bucket by water-filling).
For 1..5 buckets (cuts on multiples of 32 experts) and "top" variants (a small first bucket of 4 / 8 / 16 experts, the other cuts on
multiples of 32): share of the free per-expert gain kept, expert bytes read a routed token vs one K a layer (sum_e u_e K_e / Kbar),
and the top bucket's K above the layer's base (largest) bucket. Free K on a 0.5 grid: distinct values a layer needs.
Input: data/keptn-hy4/prof.json (hy4-flash, 41 routed layers x 512 experts, top-8, 24M prefill tokens).
Usage: python3 -I buckets.py <prof.json> > buckets.txt   (VM, ~1-2 min)"""
import json, sys, itertools, numpy as np
d = json.load(open(sys.argv[1]))
P = [np.array(c, float) for c in d['counts']['prefill'] if c]; STEP = 32
def wf(U, N, kbar, kmin, kmax):
    lo, hi = -60.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2; k = np.clip(0.5 * np.log2(np.maximum(U / N, 1e-15)) + mid, kmin, kmax)
        if (k * N).sum() / N.sum() > kbar: hi = mid
        else: lo = mid
    return float((U * 4.0 ** -k).sum()), k
def best_split(us, cs, n, ncut, first, kbar, kmin, kmax):
    cuts = list(range(STEP, n, STEP)); best = (9, None, None)
    firsts = [first] if first else [None]
    for f in firsts:
        rest = [c for c in cuts if f is None or c > f]
        for b in itertools.combinations(rest, ncut - (1 if f else 0)):
            bb = ((f,) if f else ()) + b
            e = np.array((0,) + bb + (n,)); U = cs[e[1:]] - cs[e[:-1]]; N = np.diff(e).astype(float)
            l, k = wf(U, N, kbar, kmin, kmax)
            if l < best[0]: best = (l, k, e)
    return best
VARIANTS = [('1 (one K a layer)', 0, None), ('2', 1, None), ('3', 2, None), ('4', 3, None), ('5', 4, None),
            ('2 = top 8 + rest', 1, 8), ('3 = top 8 + 2', 2, 8), ('4 = top 8 + 3', 3, 8), ('5 = top 8 + 4', 4, 8),
            ('3 = top 4 + 2', 2, 4), ('3 = top 16 + 2', 2, 16), ('4 = top 16 + 3', 3, 16)]
def layer(c, kbar, kmin, kmax):
    u = c / c.sum(); n = len(u); o = np.argsort(-u); us = u[o]; uni = 4.0 ** -kbar
    fl, kf = wf(us, np.ones(n), kbar, kmin, kmax); gain = 1 - fl / uni
    r = {'free_gain': gain, 'free_read': float((us * kf).sum()) / kbar,
         'distinct0.5': len(np.unique(np.round(kf * 2) / 2))}
    cs = np.concatenate([[0], np.cumsum(us)])
    for name, ncut, first in VARIANTS:
        if ncut == 0: r[name] = (0.0, 1.0, 0.0); continue
        l, k, e = best_split(us, cs, n, ncut, first, kbar, kmin, kmax)
        kk = np.repeat(k, np.diff(e))
        r[name] = ((1 - l / uni) / max(gain, 1e-9), float((us * kk).sum()) / kbar, float(k[0] - k[-1]))
    return r
for kbar, kmin, kmax in ((3.0, 2.0, 5.0), (4.0, 2.0, 6.0)):
    R = [layer(c, kbar, kmin, kmax) for c in P]
    med = lambda f: float(np.median([f(r) for r in R]))
    print(f'## Kbar {kbar}, K in [{kmin}, {kmax}], {len(P)} layers, medians over layers')
    print(f'free per-expert K: modelled loss gain vs one K a layer {med(lambda r: r["free_gain"]):.3f}; bytes read {med(lambda r: r["free_read"]):.3f}; '
          f'distinct K on a 0.5 grid {med(lambda r: r["distinct0.5"]):.0f} (max {max(r["distinct0.5"] for r in R)})')
    print('| buckets | share of the free gain kept | expert bytes read a routed token | top bucket K - bottom bucket K |')
    print('|---|---|---|---|')
    for name, _, _ in VARIANTS:
        print(f'| {name} | {med(lambda r: r[name][0]):.2f} | {med(lambda r: r[name][1]):.3f} | {med(lambda r: r[name][2]):.2f} |')
    print()
