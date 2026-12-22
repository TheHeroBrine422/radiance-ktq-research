# K 7 trellis with one scale per (row, 128 inputs): does it get past mad's int8 grid? i.i.d. Gaussian, 16 x 16 tiles, free start state.
import numpy as np, math, sys, os
from multiprocessing import Pool
L=16; SD=36.94579
st=np.arange(65536,dtype=np.uint64); h=(st*0xD0474B+0x2545F491)&0x3f3f3f3f
Q=(((h&255)+((h>>8)&255)+((h>>16)&255)+((h>>24)&255)).astype(np.int64)-126).astype(np.float32)
def viterbi(x,s,ds):               # x, s: [256] weight and step of each position; ds: bits of each position; returns the summed squared error
    c=np.zeros(1<<(L-ds[0]),np.float32); n=len(x)
    for i in range(n):
        d=x[i]-Q*s[i]; d*=d; d+=np.repeat(c,1<<ds[i])
        nx=ds[(i+1)%n]; c=d.reshape(1<<nx,-1).min(0)
    return float(d.min())
def bits(K,n=256): a=int(K); f=K-a; e=np.floor((np.arange(n)+1)*f+1e-9)-np.floor(np.arange(n)*f+1e-9); return (a+e).astype(int)
def job(a):
    K,g,s0,seed=a; r=np.random.default_rng(seed); B=r.standard_normal((16,128)).astype(np.float32); m=np.abs(B).max(1); ds=bits(K)
    s=(s0/SD*(m/2.75)**g).astype(np.float32); e=0
    for t in range(8): X=B[:,16*t:16*t+16]; e+=viterbi(X.T.ravel(),np.tile(s,16),ds)
    return (K,g,s0,seed,e/2048)
def int8(mode,nb=60):
    r=np.random.default_rng(99); E=[]
    for _ in range(nb):
        B=r.standard_normal((128,256))
        def rnd(s): return np.clip(np.round(B/s),-127,127)*s
        if mode[0]=='g':
            G=int(mode[1:]); X=B.reshape(128,-1,G); m=np.abs(X).max(2,keepdims=True); b=None
            for c in np.arange(.5,1.001,.02):
                s=m*c/127; e=((X-np.clip(np.round(X/s),-127,127)*s)**2).sum(2); b=e if b is None else np.minimum(b,e)
            E.append(b.sum()/B.size)
        else:                       # a scale per (row, 128 inputs) x a scale per (128 outputs, input)
            e=0
            for q in (0,128):
                X=B[:,q:q+128]; best=9
                for p in (6,10,16,24):
                    u=np.ones((128,1)); v=np.ones((1,128))
                    for _ in range(12): Y=np.abs(X)/(u*v); u*=(Y**p).mean(1,keepdims=True)**(1/p); Y=np.abs(X)/(u*v); v*=(Y**p).mean(0,keepdims=True)**(1/p)
                    top=(np.abs(X)/(u*v)).max()
                    for c in np.arange(.4,1.001,.03): s=u*v*top*c/127; best=min(best,((X-np.clip(np.round(X/s),-127,127)*s)**2).mean())
                e+=best/2
            E.append(e)
    return float(np.mean(E))
if __name__=='__main__':
    ke=lambda m:-.5*math.log2(m); n=int(sys.argv[1])
    J=[(K,g,s0,sd) for K in (5,6,6.5,7,7.5,8) for g in (0,.25,.5,.75,1) for s0 in (.84,.9,.96,1.02,1.08,1.14,1.2) for sd in range(n)]
    with Pool(int(sys.argv[2])) as p: R=p.map(job,J,chunksize=4)
    D={}
    for K,g,s0,sd,e in R: D.setdefault((K,g,s0),{})[sd]=e
    print('  K   | one scale: eff. bits | per (row,128): eff. bits  gamma s0 | error ratio [90% CI] | gain in bits for 0.125 bpw')
    for K in (5,6,6.5,7,7.5,8):
        # settings picked on even seeds, read on odd seeds
        ev=[s for s in range(n) if s%2==0]; od=[s for s in range(n) if s%2]
        pick=lambda gs:min((np.mean([D[K,g,s0][s] for s in ev]),g,s0) for g in gs for s0 in (.84,.9,.96,1.02,1.08,1.14,1.2))
        _,g0,a0=pick([0]); _,g1,a1=pick([.25,.5,.75,1]); A=np.array([D[K,g0,a0][s] for s in od]); B=np.array([D[K,g1,a1][s] for s in od])
        r=np.random.default_rng(0); bs=[(lambda i:B[i].mean()/A[i].mean())(r.integers(0,len(od),len(od))) for _ in range(2000)]
        print('%4.1f  | %.3f (s0 %.2f) | %.3f  g %.2f s0 %.2f | %.3f [%.3f, %.3f] | %+.3f'%(K,ke(A.mean()),a0,ke(B.mean()),g1,a1,B.mean()/A.mean(),*np.quantile(bs,[.05,.95]),ke(B.mean())-ke(A.mean())),flush=True)
    for m,b in (('g256',8.0625),('g128',8.125),('g64',8.25),('g32',8.5),('rc',8.25)): e=int8(m); print('int8 %-5s %.4f bpw: %.3f eff. bits'%(m,b,ke(e)),flush=True)
