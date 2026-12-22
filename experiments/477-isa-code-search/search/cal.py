#!/usr/bin/env python3
"""cal.py FILES.. (keff outputs of stage-0 lines): how well score 1 ranks exact K_eff"""
import numpy as np, sys
r = lambda x: np.argsort(np.argsort(x))
for f in sys.argv[1:]:
    d, s, n = [], [], []
    for l in open(f):
        if l[0] == "#": print(l.strip()); continue
        c = l.rstrip().split("\t"); d.append(float(c[0])); s.append(float(c[4])); n.append(c[5])
    d = np.array(d); s = np.array(s); m = s < np.median(s); print(f, len(d), "spearman %.3f, better half %.3f" % (np.corrcoef(r(d), r(-s))[0, 1], np.corrcoef(r(d[m]), r(-s[m]))[0, 1]))
    for i in np.argsort(-d)[:8]: print("  exact %+.4f score %+.4f %s" % (d[i], s[i], n[i]))
    for i in np.argsort(s)[:8]: print("     best score %+.4f exact %+.4f %s" % (s[i], d[i], n[i]))
