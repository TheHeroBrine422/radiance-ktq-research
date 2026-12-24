import json,numpy as np
from scan import MOE
R={int(l):(np.array(u),n) for l,o,u,n in json.load(open("scan.json"))}; tot=[]; H=[]
for l in MOE:
    z=np.load(f"n{l}.npz"); U,G=z["U"].astype(float),z["G"].astype(float); mu,mg=np.median(U[U>np.median(U)*.01]),np.median(G[G>np.median(G)*.01]); d=(U<1e-4*mu)|(G<1e-4*mg); n=d.sum(1); u,N=R[l]; h=np.maximum(d[:,:2048].sum(1),d[:,2048:].sum(1)); live=4096-n
    usage=lambda m: round(100*float(u[m].sum()/u.sum()),2)
    c=[int((n>=x).sum()) for x in (1024,2048,3072,3686,4055,4096)]; H.append(np.r_[n]); tot.append(d.mean())
    print("L",l,"dead",round(100*d.mean(),2),"% | experts with >=25/50/75/90/99/100% dead",c,"| share of picks of >=50% / >=90% dead",usage(n>=2048),usage(n>=3686),"| energy left up/down in >=90% dead", np.round([U[n>=3686].sum(1).mean()/U.sum(1).mean(),G[n>=3686].sum(1).mean()/G.sum(1).mean()],3) if (n>=3686).any() else "-","| live max",int(live.max()),"corr(log picks,dead)",round(float(np.corrcoef(np.log(u+1),n)[0,1]),2))
print("mean dead %",100*np.mean(tot)); n=np.concatenate(H); print("experts total",len(n),"with >=50%:",int((n>=2048).sum()),">=90%:",int((n>=3686).sum()),"all:",int((n==4096).sum()))
