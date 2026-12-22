# Codebooks for f16 math at K 5-10: effective bits on i.i.d. Gaussian, 256-value tiles, free start state, one scale; scale picked on even seeds, read on odd ones.
import numpy as np, math, sys
from statistics import NormalDist
from multiprocessing import Pool
def by(h,b=8): m=(1<<b)-1; return sum(((h>>(8*i))&m).astype(np.int64) for i in range(4))
def ideal(L):
    n=1<<L; nd=NormalDist(); g=np.array([nd.inv_cdf((i+.5)/8192) for i in range(8192)]); q=np.interp((np.arange(n)+.5)/n,(np.arange(8192)+.5)/8192,g)
    v=np.empty(n); v[(np.arange(n,dtype=np.uint64)*np.uint64(0x9E3779B1)%np.uint64(1<<32)).argsort()]=q; return v
def make(name):
    s=np.arange(65536,dtype=np.uint64)
    if name=='mad': v=by((s*0xD0474B+0x2545F491)&0xffffffff,6)
    elif name=='mul1': v=by((s*0x83DCD12D)&0xffffffff)
    elif name=='3x10': h=(s*0x83DCD12D)&0xffffffff; v=((h&1023)+((h>>11)&1023)+((h>>22)&1023)).astype(np.int64)
    elif name=='mul1bf': v=by((s*0x83DCD12D)&0xffffffff)
    elif name=='ideal16': v=ideal(16)
    elif name=='ideal20': v=ideal(20)
    v=np.asarray(v,np.float64); v=v-v.mean(); v/=v.std()
    return v.astype(np.float32)
CB={}
def job(a):
    name,K,s0,seed,nt=a
    if name not in CB: CB[name]=make(name)
    V=CB[name]*np.float32(s0); L=int(np.log2(len(V))); r=np.random.default_rng(seed); e=0
    f=K-int(K); ds=(int(K)+(np.floor((np.arange(256)+1)*f+1e-9)-np.floor(np.arange(256)*f+1e-9))).astype(int)
    for t in range(nt):
        x=r.standard_normal(256).astype(np.float32); c=np.zeros(1<<(L-ds[0]),np.float32)
        for i in range(256):
            d=x[i]-V; d*=d; d+=np.repeat(c,1<<ds[i]); nx=ds[(i+1)%256]; c=d.reshape(1<<nx,-1).min(0)
        e+=float(c.min())
    return (name,K,s0,seed,e/256/nt)
if __name__=='__main__':
    P=int(sys.argv[1]); S=(1.02,1.08,1.14,1.2,1.26); J=[]
    for n in ('mad','mul1','3x10','ideal16'):
        for K in (5,6,7,8,8.5,9,10): J+=[(n,K,s,sd,6) for s in S for sd in range(12)]
    for K in (6,7,8,9,10): J+=[('ideal20',K,s,sd,1) for s in (1.02,1.08,1.14) for sd in range(12)]
    with Pool(P) as p: R=p.map(job,J,chunksize=1)
    D={}
    for n,K,s,sd,e in R: D.setdefault((n,K,s),{})[sd]=e
    ke=lambda m:-.5*math.log2(m)
    print('K    '+'  '.join('%8s'%n for n in ('mad','mul1','3x10','ideal16','ideal20')))
    for K in (5,6,7,8,8.5,9,10):
        o=[]
        for n in ('mad','mul1','3x10','ideal16','ideal20'):
            ss=[s for (a,k,s) in D if a==n and k==K]
            if not ss: o.append('       -'); continue
            s=min(ss,key=lambda s:np.mean([D[n,K,s][i] for i in range(0,12,2)])); o.append('%8.2f'%ke(np.mean([D[n,K,s][i] for i in range(1,12,2)])))
        print('%-4.1f '%K+'  '.join(o),flush=True)
    r=np.random.default_rng(5); x=r.standard_normal(10**6).astype(np.float32)*0.7371
    b=(np.round(x.view(np.uint32).astype(np.float64)/65536)*65536).astype(np.uint32).view(np.float32)
    print('rounding the value to bf16 alone: %.2f eff. bits; to f16: %.2f'%(ke(np.mean((x-b)**2)/np.mean(x**2)),ke(np.mean((x-x.astype(np.float16))**2)/np.mean(x**2))))
