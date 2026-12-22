import numpy as np, math, time
rng=np.random.default_rng(1)
def madvals():
    st=np.arange(65536,dtype=np.uint64); h=(st*0xD0474B+0x2545F491)&0x3f3f3f3f
    s=((h&255)+((h>>8)&255)+((h>>16)&255)+((h>>24)&255)).astype(np.float64)-126
    return s/36.94579, s
mad,_=madvals()
from statistics import NormalDist
nd=NormalDist()
def ideal(L):
    n=1<<L; # Gaussian quantiles, fine grid, spread over states by a multiplicative hash
    q=np.array([nd.inv_cdf((i+.5)/4096) for i in range(4096)]); q=np.interp((np.arange(n)+.5)/n,(np.arange(4096)+.5)/4096,q)
    if n>65536: pass
    perm=(np.arange(n,dtype=np.uint64)*np.uint64(0x9E3779B1)%np.uint64(1<<32)).argsort()
    v=np.empty(n); v[perm]=q; return v/v.std()
def trellis(x,vals,L,K):
    # x: [T]; free start; returns mse
    n=1<<L; nodes=1<<(L-K); c=np.zeros(nodes,np.float32); v=vals.astype(np.float32)
    kk=1<<K
    for xi in x:
        d=(xi-v); d*=d                      # state s = (k<<(L-K))|g ; in-node s>>K ; out-node s&(nodes-1)
        d+=np.repeat(c,kk)
        c=d.reshape(kk,nodes).min(0)
    return float(c.min())/len(x)
def best(vals,L,K,tiles,al):
    r=[]
    for a in al: r.append((np.mean([trellis(t,vals*a,L,K) for t in tiles]),a))
    return min(r)
keff=lambda m:-.5*math.log2(m)
T=[rng.standard_normal(256).astype(np.float32) for _ in range(10)]
big=rng.standard_normal(400000)
# floor: nearest value of the int grid, every value always reachable
fl=[]
for a in np.arange(.9,1.5,.02):
    g=np.arange(-122,122)/36.94579*a; st=g[1]-g[0]
    q=np.clip(np.round(big/st),-122,121)*st; fl.append((np.mean((big-q)**2),a))
m,a=min(fl); print('int grid of mad, every value reachable: mse %.2e  = %.2f bits (scale %.2f)'%(m,keff(m),a))
# int8, one scale per 128 inputs
G=big[:399872].reshape(-1,128); am=np.abs(G).max(1,keepdims=True); bm=None
for c in np.arange(.5,1.001,.02):
    s=am*c/127; e=((G-np.clip(np.round(G/s),-127,127)*s)**2).mean(1)
    bm=e if bm is None else np.minimum(bm,e)
print('int8, a scale per 128: mse %.2e = %.2f bits'%(bm.mean(),keff(bm.mean())))
s=np.sqrt((G**2).mean(1,keepdims=True)); 
one=min(np.mean((big-np.clip(np.round(big/st),-127,127)*st)**2) for st in np.arange(.02,.05,.0005)); print('int8, one scale for all: mse %.2e = %.2f bits'%(one,keff(one)))
I16=ideal(16)
print(' K | ideal limit | mad L16      | ideal values L16 | loss mad / ideal')
t0=time.time()
for K in (3,4,5,6,7,8):
    al=(1.0,1.03,1.06) if K<6 else (1.0,1.05,1.1,1.16)
    a1=best(mad,16,K,T,al); a2=best(I16,16,K,T,al)
    print('%2d | %.2e | %.2e %.2f | %.2e %.2f | %.2f / %.2f bit'%(K,4.0**-K,a1[0],keff(a1[0]),a2[0],keff(a2[0]),K-keff(a1[0]),K-keff(a2[0])),a1[1],a2[1],flush=True)
I20=ideal(20)
for K in (7,8):
    a3=best(I20,20,K,T[:3],(1.05,)); a2=best(I16,16,K,T[:3],(1.05,)); print('ideal values K%d same 3 tiles: L16 %.2f bits, L20 %.2f bits'%(K,keff(a2[0]),keff(a3[0])),round(time.time()-t0),'s',flush=True)
