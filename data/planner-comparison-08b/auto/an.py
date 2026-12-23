import json,sys,numpy as np
sys.path.insert(0,"/workspace/radiance-ktq-research/tools/eval"); import typical as ty
H="/var/tmp/ktqar-w475/"; meta=json.load(open(H+"slices/AUDIT.json"))["docs"]; cat=np.array([d["category"] for d in meta])
def new(l,m="_model"): k=json.load(open(f"reads/{l}.AUDIT.json")); assert k["doc"]==list(range(600)); return np.array(k["kl_sum"+m]),np.array(k["rows"+m])
def old(l):
    k=json.load(open(H+f"kl/{l}.AUDIT.json")); z=np.zeros(600); z[k["doc"]]=k["kl_sum"]; return z
_s=ty.stat; ty.stat=lambda A,B: _s(A,B,boots=300)
P=lambda s: f"typ {s['hl']:+.2f} [{s['lo']:+.2f},{s['hi']:+.2f}] pooled {s['pooled']:+.2f} better {s['better']}/{s['n']} >1.5x {s['over15']} ex {s['excess']:.2f}"
def pci(a,b,n=4000): r=np.random.default_rng(0); i=r.integers(0,600,(n,600)); q=100*(a[i].sum(1)/b[i].sum(1)-1); return f"pooled CI [{np.percentile(q,2.5):+.2f},{np.percentile(q,97.5):+.2f}]"
R=new("root")[0]; Ro=new("root","")[0]; print("root old mask vs phase 1 read",Ro.sum()/old("root").sum()-1, "KL new mask",R.sum()/new("root")[1].sum())
A={m:[new(f"{m}{i}")[0] for i in range(3)] for m in ("fd","grad")}; Ao={m:[new(f"{m}{i}","")[0] for i in range(3)] for m in ("fd","grad")}
for m in A:
    for i in range(3): print(m,i,"new mask",P(ty.stat([A[m][i]],[R])),pci(A[m][i],R),"| old",P(ty.stat([Ao[m][i]],[Ro])),pci(Ao[m][i],Ro))
    print(m,"mean of 3",P(ty.stat(A[m],[R]*3)),"old",P(ty.stat(Ao[m],[Ro]*3)))
print("grad vs fd",P(ty.stat(A["grad"],A["fd"])))
for l in ("O1a-2","O1b-4","O1c-4","G-1","R-8","P1-2","L1b-4","F1b-5","O2b-1"): print(l,"old mask vs root",P(ty.stat([old(l)],[old("root")])))
O1=[old(x) for x in ("O1a-2","O1b-4","O1c-4")]; print("O1 mean",P(ty.stat(O1,[old("root")]*3)))
for l in ("G-1","O1a-2","P1-2","L1b-4"):
    for m in Ao:
        for i in range(3): print(m,i,"vs",l,P(ty.stat([Ao[m][i]],[old(l)])),pci(Ao[m][i],old(l)))
        print(m,"mean vs",l,P(ty.stat(Ao[m],[old(l)]*3)))
print("fd vs O1 arm",P(ty.stat(Ao["fd"],O1)))
import collections
print(collections.Counter(cat)); G={"web":"general","encyclopedic":"general","books":"general","science":"general","legal":"general","qa":"general","reasoning":"math"}; g=np.array([G.get(c,c) for c in cat])
for t in sorted(set(g)):
    k=g==t; print(t,k.sum(),"fd",P(ty.stat([x[k] for x in A["fd"]],[R[k]]*3)),"| grad",P(ty.stat([x[k] for x in A["grad"]],[R[k]]*3)),"| O1a",P(ty.stat([old("O1a-2")[k]],[old("root")[k]])))
