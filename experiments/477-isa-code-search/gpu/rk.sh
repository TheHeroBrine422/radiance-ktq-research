#!/bin/bash
# rk.sh K: V = 2 candidates (GPU climbs, the CPU's confirmed ones) on 8-tile rings, 512 tiles of seed 5550; then the best 3 of all, the best 3 kernel-ready ("plain") and the best 2 of the simplest form on 2,048 fresh tiles (seed 2490) with the references, scales fitted on 512 other tiles
cd /data/w490/gx; K=$1; python3 - $K <<'P'
import sys,os; K=sys.argv[1]; o=[]; s=set()
def add(f,n,t=lambda x:True):
    q=0
    if not os.path.exists(f): return
    for l in open(f):
        c=l.rstrip("\n").split("\t")
        if ";" not in c[-1] or c[-1] in s or not t(c[-2]): continue
        s.add(c[-1]); o.append(c[-2]+"\t"+c[-1]); q+=1
        if q>=n: return
add(f"out/v2p_K{K}",20); add(f"out/v2c_K{K}",14); add("out/v2c_K2",8); add(f"csin_K{K}",9)
open(f"rk_K{K}.in","w").write("\n".join(o)+"\n")
P
./g.sh 20 $K 5550 0 512 8 rk_K$K.in out/rk V=2 | tail -1; python3 - $K <<'P'
import sys; K=sys.argv[1]; R=[]
for l in open("out/rk"):
    c=l.rstrip("\n").split("\t")
    if c[3]==K: d=c[8].split(); R.append((sum(map(float,d))/len(d),c[0],c[1]))
R.sort(); out=[]
def plain(p): a,b=p.split(";"); h=a.split("/")[0].split(","); t=b.split(","); return h[1:6]==["0","0","0","15","0"] and t[1]=="15" and t[2]=="0"
def take(t,n):
    q=0
    for r in R:
        if t(r) and r not in out and q<n: out.append(r); q+=1
take(lambda r:1,3); take(lambda r:plain(r[2]),3); take(lambda r:r[1].startswith("MAD24(UCC)") and plain(r[2]),2)
open(f"fin_K{K}.in","w").write("\n".join(r[1]+"\t"+r[2] for r in out)+"\n")
P
./g.sh 16 $K 2490 0 2048 1 ref out/gfin fit=512; grep -E "^(mad|n8|pkb)	" csin_K$K > refs_K$K; ./g.sh 20 $K 2490 0 2048 8 refs_K$K out/gfin fit=512; ./g.sh 20 $K 2490 0 2048 8 fin_K$K.in out/gfin V=2 fit=512
