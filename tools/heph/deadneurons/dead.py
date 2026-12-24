import json,numpy as np
from safetensors import safe_open
from concurrent.futures import ProcessPoolExecutor
import os; CK=os.environ["CK"]  # the release folder; wm=json.load(open(CK+"/consolidated.safetensors.index.json"))["weight_map"]
from scan import MOE
A=(np.array([0,.5,1,1.5,2,3,4,6]*2)**2).astype(np.float32); T=np.array([A[b&15]+A[b>>4] for b in range(256)],np.float32)
def one(l):
    fh={}; g=lambda k:(fh.get(wm[k]) or fh.setdefault(wm[k],safe_open(CK+"/"+wm[k],"np").__enter__())).get_tensor(k); U=np.zeros((512,4096)); G=np.zeros((512,4096)); S=np.zeros((512,128))
    for e in range(512):
        w=g(f"layers.{l}.experts.{e}.w1.weight"); s=g(f"layers.{l}.experts.{e}.w1.weight_scale").astype(np.float64); U[e]=(T[w].reshape(4096,24,16).sum(2)*4.0**(s-127)).sum(1)
        w=g(f"layers.{l}.experts.{e}.w2.weight"); s=g(f"layers.{l}.experts.{e}.w2.weight_scale").astype(np.float64); f=np.repeat(4.0**(s-127),16,1).astype(np.float32); G[e,0::2]=(A[w&15]*f).sum(0); G[e,1::2]=(A[w>>4]*f).sum(0); S[e]=s.max(0)
    np.savez(f"n{l}.npz",U=U.astype(np.float32),G=G.astype(np.float32),S=S)
    ru=U/np.median(U,1,keepdims=True); rd=G/np.median(G,1,keepdims=True); d=(ru<1e-4)|(rd<1e-4); b=d.reshape(512,128,32); full=b.all(2); some=b.any(2)&~full; h=full.reshape(512,2,64).sum(2); n=d.sum(1)
    cr=ru*rd; v=np.sort(cr.ravel()); q=[float((cr<t).mean()) for t in (1e-8,1e-6,1e-4,1e-3,1e-2,.05)]
    return l,float(d.mean()),float(full.mean()),float(some.mean()),[int(x) for x in np.quantile(n,[0,.01,.1,.5,.9,1])],int(full.sum(1).min()),int(h.min()),[round(x,4) for x in q],float(((ru<1e-4)&(rd<1e-4)).sum()/max(1,d.sum()))
if __name__=="__main__":
    t=[]
    with ProcessPoolExecutor(8) as p:
        for l,dd,f,so,n,mn,mh,q,both in p.map(one,MOE):
            t.append((dd,f)); print("L",l,"dead",round(100*dd,2),"% | whole groups of 32 dead",round(100*f,2),"% partly",round(100*so,2),"% | dead a expert min/1/10/50/90/max",n,"| fewest dead groups an expert",mn,"a half",mh,"| both matrices",round(both,2),"| product below 1e-8/6/4/3/2/.05",q,flush=True)
    print("mean",np.mean(t,0))
