#!/usr/bin/env python3
"""w333: what per-expert K (v4 B17) does to the expert bytes a decode step READS and to the bytes of the hot set, under w264's
usage model (loss = sum_e u_e 4^-K_e, equal file bytes, K in [kmin, kmax], classes = contiguous usage-sorted groups on
multiples of 32 experts, K per class by water-filling; kclasses.py's model, same input).
Reads per routed token are proportional to sum_e u_e K_e (usage-weighted K); uniform reads kbar. Also: distinct K values a
layer needs when free K is rounded to a 0.5 / 0.25 grid, and the bytes of the experts carrying 90 % of routing.
Input: data/keptn-hy4/prof.json (hy4-flash, 41 routed layers x 512 experts, 24M prefill tokens).
Usage: python3 -I bytesread.py <prof.json> > bytesread.txt  (VM, seconds)"""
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
def hot_bytes(u, k, share=0.9):                       # bytes (in K units) of the fewest experts carrying `share` of routing
    o = np.argsort(-u); c = np.cumsum(u[o]); n = int(np.searchsorted(c, share)) + 1
    return n, float(k[o][:n].sum())
def layer(c, kbar, kmin, kmax):
    u = c / c.sum(); n = len(u)
    o = np.argsort(-u); us = u[o]
    _, kf = wf(us, np.ones(n), kbar, kmin, kmax)
    kfree = np.empty(n); kfree[o] = kf
    r = {'free_read': float((u * kfree).sum()) / kbar}
    for g in (0.5, 0.25):
        r[f'distinct{g}'] = len(np.unique(np.round(kfree / g) * g))
    cs = np.concatenate([[0], np.cumsum(us)]); cuts = list(range(STEP, n, STEP)); uni = 4.0 ** -kbar
    free_l = float((us * 4.0 ** -kf).sum())
    r['free_gain'] = 1 - free_l / uni
    for C in (2, 3, 4):
        best = (9, None)
        for b in itertools.combinations(cuts, C - 1):
            e = np.array((0,) + b + (n,)); U = cs[e[1:]] - cs[e[:-1]]; N = np.diff(e).astype(float)
            l, k = wf(U, N, kbar, kmin, kmax)
            if l < best[0]: best = (l, np.repeat(k, np.diff(e)))
        kc = np.empty(n); kc[o] = best[1]
        r[f'c{C}_read'] = float((u * kc).sum()) / kbar
        r[f'c{C}_kept'] = (1 - best[0] / uni) / max(1e-9, r['free_gain'])
        if C == 3: k3 = kc
    nh, bu = hot_bytes(u, np.full(n, kbar)); _, bf = hot_bytes(u, kfree); _, b3 = hot_bytes(u, k3)
    r['hot_n'] = nh / n; r['hot_free'] = bf / bu; r['hot_c3'] = b3 / bu
    return r
for kbar, kmin, kmax in ((2.5, 2.0, 5.0), (3.0, 2.0, 5.0), (3.5, 2.0, 5.0), (4.0, 2.0, 6.0)):
    R = [layer(c, kbar, kmin, kmax) for c in P]
    med = lambda f: float(np.median([r[f] for r in R])); q = lambda f, p: float(np.percentile([r[f] for r in R], p))
    print(f'Kbar {kbar} K in [{kmin}, {kmax}], {len(P)} layers (median [p10, p90] over layers):')
    print(f'  expert bytes read a routed token vs uniform: free {med("free_read"):.3f} [{q("free_read",10):.3f}, {q("free_read",90):.3f}]'
          + ''.join(f' | {C} classes {med(f"c{C}_read"):.3f} [{q(f"c{C}_read",10):.3f}, {q(f"c{C}_read",90):.3f}]' for C in (2, 3, 4)))
    print(f'  modelled loss gain vs one K a layer: free {med("free_gain"):.3f}; share of it kept by 2 / 3 / 4 classes: '
          + ' / '.join(f'{med(f"c{C}_kept"):.2f}' for C in (2, 3, 4)))
    print(f'  distinct K values a layer needs, free K rounded to 0.5 / 0.25: {med("distinct0.5"):.0f} / {med("distinct0.25"):.0f}'
          f' (max {max(r["distinct0.5"] for r in R)} / {max(r["distinct0.25"] for r in R)})')
    print(f'  hot set (experts carrying 90 % of routing): {med("hot_n"):.2f} of the experts; its bytes vs uniform: free {med("hot_free"):.3f}'
          f' | 3 classes {med("hot_c3"):.3f}')
