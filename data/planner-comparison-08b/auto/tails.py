import sys,numpy as np
sys.path.insert(0,"/workspace/radiance-ktq-research/tools/eval"); import typical as ty
L=["root","fd0","fd1","fd2","grad0","grad1","grad2","O1a-2","G-1"]; D={l:np.load(f"/tmp/w475/rows/{l}.rows.npz") for l in L}; doc=D["root"]["doc"]; R=D["root"]; n=np.bincount(doc,minlength=600); tr=np.bincount(doc,R["top1"],600)
print("rows",len(doc),"root top-1",100*R["top1"].mean(),"p99,p99.9",np.quantile(R["kl"],[.99,.999]))
for l in L:
    assert (D[l]["doc"]==doc).all()
    if l=="root": continue
    t=ty.tails(D[l]["kl"],R["kl"],doc,boots=100); q=ty.top1(np.bincount(doc,D[l]["top1"],600),tr,n,boots=400); print(l,f"top-1 {q['arm']:.2f} vs root {q['pp']:+.2f} [{q['lo']:+.2f},{q['hi']:+.2f}] |"," | ".join(f"p{100*x['q']:g} {x['a']:.3f} vs {x['b']:.3f} {x['ratio']:+.1f} [{x['lo']:+.1f},{x['hi']:+.1f}]" for x in t),flush=True)
for m in ("fd","grad"):
    k=np.concatenate([D[m+str(i)]["kl"] for i in range(3)]); r=np.tile(R["kl"],3); d=np.tile(doc,3); t=ty.tails(k,r,d,boots=60); q=ty.top1(np.mean([np.bincount(doc,D[m+str(i)]["top1"],600) for i in range(3)],0),tr,n,boots=400); print(m,"three seeds",f"top-1 {q['arm']:.2f} {q['pp']:+.2f} [{q['lo']:+.2f},{q['hi']:+.2f}]",[(x["q"],round(x["a"],3),round(x["ratio"],1),round(x["lo"],1),round(x["hi"],1)) for x in t],flush=True)
g=np.array([0]);import json; c=np.array([x["category"] for x in json.load(open("/var/tmp/ktqar-w475/slices/AUDIT.json"))["docs"]]); k=c[doc]=="tools"
for l in ("fd0","fd1","fd2"): t=ty.tails(D[l]["kl"][k],R["kl"][k],doc[k],qs=(.99,),boots=100); print("tools",k.sum(),l,[(round(x["a"],3),round(x["ratio"],1),round(x["lo"],1),round(x["hi"],1)) for x in t])
