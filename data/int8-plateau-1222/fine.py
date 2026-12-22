# mad with finer bytes (6 / 7 / 8 bits of each hash byte summed) on the same L16 trellis: effective bits, one scale, i.i.d. Gaussian. Only usable with f16 math (the sums no longer fit int8).
import numpy as np, sys, math
from multiprocessing import Pool
import k7scale as M
h=(M.st*0xD0474B+0x2545F491)&0xffffffff
def cb(nb):
    m=(1<<nb)-1; v=sum(((h>>(8*i))&0xff&m).astype(np.int64) for i in range(4)).astype(np.float32); v-=2*m
    return (v/v.std()).astype(np.float32)
CB={b:cb(b) for b in (6,7,8)}
def job(a):
    K,b,s0,seed=a; M.Q=CB[b]; r=np.random.default_rng(seed); x=r.standard_normal((8,256)).astype(np.float32); ds=M.bits(K); s=np.full(256,s0,np.float32)
    return (K,b,s0,seed,sum(M.viterbi(t,s,ds) for t in x)/2048)
if __name__=='__main__':
    n=16; S0=(1.02,1.08,1.14,1.2,1.26); Ks=(6,6.5,7,7.5,8)
    J=[(K,b,s,sd) for K in Ks for b in CB for s in S0 for sd in range(n)]
    with Pool(int(sys.argv[1])) as p: R=p.map(job,J,chunksize=2)
    D={}
    for K,b,s,sd,e in R: D.setdefault((K,b,s),{})[sd]=e
    ke=lambda m:-.5*math.log2(m)
    for K in Ks:
        o=[]
        for b in CB:
            s=min(S0,key=lambda s:np.mean([D[K,b,s][i] for i in range(0,n,2)])); o.append('%d-bit bytes %.3f (s0 %.2f)'%(b,ke(np.mean([D[K,b,s][i] for i in range(1,n,2)])),s))
        print('K %.1f: '%K+' | '.join(o),flush=True)
