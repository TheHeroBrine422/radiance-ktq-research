#!/bin/bash
# v2one.sh NP (thor): the simplest V = 2 code (and mad, for the check) at L20 with every tile its own ring, exact, 512 tiles of seed 2490, against exact mad L16 on the same tiles (../search/rg/m16_K*)
cd /data/work/w490/search; for K in 2 2.5 3; do o=rg/v2one_K$K; [ -s $o.ok ] && continue; rm -f $o; (grep "^MAD24(UCC)" rg/fin_K$K | head -1 | cut -f1,2; printf "mad\t2,0,0,0,15,0,0,0/28,1,0,0,0,0,2,2,2,0,d0474b,2545f491/9,3,0,0,0,0,2,2,2,0,3f3f3f3f,0\n") | ./isearch_x ring K=$K L=20 np=$1 ring=1 seed=2490 nt=512 self=1 out=$o && echo ok > $o.ok; done
python3 - <<'P'
import math,random
for K in ("2","2.5","3"):
    m=[float(x) for x in open(f"rg/m16_K{K}").readline().rstrip().split("\t")[8].split()][:512]
    for l in open(f"rg/v2one_K{K}"):
        c=l.rstrip().split("\t"); d=[float(x) for x in c[8].split()]; r=random.Random(1); u=list(zip(d,m)); g=lambda q:-math.log(sum(a for a,_ in q)/sum(b for _,b in q),4); s=sorted(g([r.choice(u) for _ in u]) for _ in range(2000)); print(f"V2ONE K {K} {c[0]} one-tile rings L20: over exact mad L16 {g(u):+.4f} [{s[50]:+.4f}, {s[1949]:+.4f}] ({len(d)} tiles)")
P
