#!/usr/bin/env python3
# seqagg.py o/*: src/seq.cpp's lines -> bit over the joint 8-tile ring, bootstrap over rings
import json,sys,math,random
from collections import defaultdict
d=defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l); d[r["K"],r["L"],r["n"]].append(r)
bit=lambda a,b: .5*math.log2(b/a)
for k in sorted(d):
    R=d[k]; ks=[x for x in R[0] if x not in("K","L","M","n","ring")]; print(f"K {k[0]:g} L{k[1]} n {k[2]} rings {len(R)}")
    for a in ks:
        g=lambda S: bit(sum(r[a] for r in S)/len(S), sum(r["joint"] for r in S)/len(S))
        rnd=random.Random(1); b=sorted(g([rnd.choice(R) for _ in R]) for _ in range(1000)); print(f"  {a:8s} {g(R):+.4f} [{b[25]:+.4f}, {b[975]:+.4f}]")
