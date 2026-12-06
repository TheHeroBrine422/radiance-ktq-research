#!/usr/bin/env python3
"""w296 ksnsum.py -- data/bench/ksn<N>-* (1 row a8q) and ksm<N>-* (2 / 4 / 8 rows a8): per rate, shape and rows the median us over rounds
by forced K slices (0 = the shipped rule) and the best, as a ratio to the rule"""
import glob, re, statistics as st, collections
d = collections.defaultdict(list)
for f in glob.glob('data/bench/ks[nm]*-hs-K*-r*.txt'):
    m = re.match(r'.*/ks[nm](\d+)-hs-K([0-9.]+)-r\d+\.txt', f); n, k = int(m.group(1)), m.group(2)
    for l in open(f):
        s = l.split()
        if len(s) >= 9 and s[1].isdigit() and s[8] == 'y': d[(k, s[0], int(s[3]), n)].append(float(s[5]))
ns = sorted({key[3] for key in d})
for k in sorted({key[0] for key in d}, key=float):
    print(f"K{k}: us (median of rounds) by forced slices (0 = the rule)")
    print("shape  rows " + " ".join(f"{n:>6}" for n in ns) + "   best")
    for sh in ('k1024', 'k512', 'ab'):
        for M in (1, 2, 4, 8):
            v = {n: st.median(d[(k, sh, M, n)]) for n in ns if d[(k, sh, M, n)]}
            if not v: continue
            b = min(v, key=v.get)
            print(f"{sh:6s} {M:4d} " + " ".join(f"{v.get(n, 0):6.1f}" for n in ns) + f"   {b} ({v[b] / v[0]:.3f})")
