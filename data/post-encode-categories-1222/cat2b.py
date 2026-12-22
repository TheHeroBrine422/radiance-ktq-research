import json,glob,os,random,math
from collections import defaultdict
def load(p):
    r=json.load(open(p)); return {d:(k,n,c) for d,k,n,c in zip(r['doc'],r['kl_sum'],r['rows'],r['category'])} if 'category' in r else None
def find(s,rid):
    for p in sorted(glob.glob(f"reads/{s}/{rid}@*.json")):
        return load(p)
def cmp(slices,rid,base='root'):
    G=defaultdict(list)
    for s in slices:
        a,b=find(s,rid),find(s,base)
        if not a or not b: continue
        for d in a:
            if d in b: G[a[d][2]].append((b[d][0],a[d][0],a[d][1]))
    R=random.Random(0); out={}
    for c,v in G.items():
        f=lambda w:100*(sum(x[1] for x in w)/sum(x[0] for x in w)-1); bs=sorted(f([v[R.randrange(len(v))] for _ in v]) for _ in range(600))
        out[c]=(len(v),sum(x[2] for x in v),f(v),bs[30],bs[569])
    return out

ids=['r0002','r0003','r0013']
for r in ids:
    o=cmp(['L','AUD','TL','TA'],r); print(r)
    for c in sorted(o): print('  %-14s docs %4d rows %7d  %+.2f [%+.2f, %+.2f]'%((c,)+o[c]))
