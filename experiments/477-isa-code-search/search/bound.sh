#!/bin/bash
# bound.sh THREADS: Lloyd-optimised free tables at L16 from three starts (GF2, a table with even branches and merges, a random one)
cd /data/work/w490/search; mkdir -p r/bound
python3 - <<P
import numpy as np, os
from statistics import NormalDist
Q=np.array([NormalDist().inv_cdf((i+.5)/65536) for i in range(65536)]); rng=np.random.default_rng(1)
def strat(k):
    R=1<<k; mid=1<<(16-2*k); s=np.arange(65536); r=s&(R-1); t=s>>(16-k); md=(s>>k)&(mid-1)
    pr=np.argsort(rng.random((mid,R)),1); pt=np.argsort(rng.random((mid,R)),1); pc=np.argsort(rng.random((mid,R)),1); cell=pc[md,(pr[md,r]+pt[md,t])%R]; fine=np.empty(65536); n=65536>>k
    for c in range(R): fine[cell==c]=rng.permutation(n)
    return Q[(cell*n+fine).astype(int)]
Q[rng.permutation(65536)].astype(np.float32).tofile("r/bound/rand.f32")
for k in (2,3,4): strat(k).astype(np.float32).tofile(f"r/bound/strat{k}.f32")
P
cp gf2.f32 r/bound/
for K in ${KS:-2 3 4 2.5 1.5 5}; do for s in gf2 strat rand; do i=$s; [ $s = strat ] && { i=strat$K; [ -f r/bound/$i.f32 ] || continue; }; [ $s = rand ] && [ $K = 2.5 -o $K = 1.5 -o $K = 5 ] && continue
o=r/bound/$s-K$K; [ -s $o.f32 ] || ./lloyd $K r/bound/$i.f32 $o.f32 ${IT:-10} 16384 $1 4096 20 > $o.log; done; done; echo BOUND
