import json,glob,numpy as np
from math import log
import sys   # scan490.py DIR (with iid.json and runs/C, E, F, G): the scale scans of rcF.sh and rcG.sh
D=sys.argv[1] + "/"; iid=json.load(open(D+"iid.json")); X={}; S={}
for d in "CEFG":
    for f in glob.glob(f"{D}runs/{d}/*.jsonl"):
        for l in open(f): j=json.loads(l); X[d,j["bits"],(j["layer"],j["w"]),j["spec"]]=j["rel"]["B"]; S[d,j["bits"],(j["layer"],j["w"]),j["spec"]]=j["scale"]
for K,(d,n) in {2.:("E","n8uu"),2.5:("E","n8uu"),3.:("C","n8L20"),4.:("E","n8uu")}.items():
    T=sorted({k[2] for k in X if k[0]=="F" and k[1]==K}); P=[]; best=[]
    if not T: continue
    for t in T:
        s16=S["F",K,t,"mad16"]; p=[(S["F",K,t,a]/s16,X["F",K,t,a]) for a in ("n8s100","n8s104","n8s108")]+[(S[d,K,t,n]/s16,X[d,K,t,n])]; x=np.array([q[0] for q in p]); y=np.array([-log(q[1],4) for q in p]); c=np.polyfit(x,y,2); b=-c[1]/2/c[0]; best.append(b); P.append([y[0]-y[1],y[2]-y[1],y[3]-y[1],x[3],np.polyval(c,b)-y[1],np.polyval(c,b)-y[0]])
    A={"n8s100":1.0,"n8s104":1.04,"n8s108":1.08,"n8s113":1.13}; print("K",K,len(T),"tensors, n8 mean bits against 1.04:"," ".join("%.2f: %+.4f"%(v,np.mean([-log(X[e,K,t,a]/X["F",K,t,"n8s104"],4) for t in T])) for a,v in A.items() for e in ("F","G") if all((e,K,t,a) in X for t in T)),"| own point %.3f: %+.4f"%(np.mean([S[d,K,t,n]/S["F",K,t,"mad16"] for t in T]),np.mean([-log(X[d,K,t,n]/X["F",K,t,"n8s104"],4) for t in T])))
    x=np.array([q for t in T for q in [1,1.04,1.08,S[d,K,t,n]/S["F",K,t,"mad16"]]]); Y=[]
    for t in T: Y+= [-log(X["F",K,t,a]/X["F",K,t,"n8s104"],4) for a in ("n8s100","n8s104","n8s108")]+[-log(X[d,K,t,n]/X["F",K,t,"n8s104"],4)]
    Y=np.array(Y).reshape(len(T),4); x=x.reshape(len(T),4)
    def b(ix): c=np.polyfit(x[ix].ravel(),Y[ix].ravel(),2); return -c[1]/2/c[0] if c[0]<0 else 9
    r=np.random.RandomState(0); bs=sorted(b(r.randint(0,len(T),len(T))) for _ in range(2000)); print("    parabola through all points: best code_scale %.3f [%.3f, %.3f]"%(b(np.arange(len(T))),bs[50],bs[1949]))
    for a,z in (("m16s","mad L16"),("pkbs","pkb L20")):
        N=sorted({k[3] for k in X if k[0]=="G" and k[1]==K and k[3].startswith(a)}); U=[t for t in T if all(("G",K,t,q) in X for q in N) and N]
        if U: print("    "+z,len(U),"tensors, against mad L16 at its own scale:"," ".join("%s: %+.4f"%(q[len(a):],np.mean([-log(X["G",K,t,q]/X["G",K,t,"mad16"],4) for t in U])) for q in N))
