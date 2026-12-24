import json,sys,numpy as np
from safetensors import safe_open
from concurrent.futures import ProcessPoolExecutor
import os; CK=os.environ["CK"]  # the release folder; wm=json.load(open(CK+"/consolidated.safetensors.index.json"))["weight_map"]
MOE=[5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66]
def one(l):
    fh={}; g=lambda k:(fh.get(wm[k]) or fh.setdefault(wm[k],safe_open(CK+"/"+wm[k],"np").__enter__())).get_tensor(k); out=[]
    for e in range(512):
        r=[]
        for m in ("w1","w2"):
            w=g(f"layers.{l}.experts.{e}.{m}.weight"); s=g(f"layers.{l}.experts.{e}.{m}.weight_scale"); nz=(w&0x77)!=0
            r+= [float(nz.mean()), float((s==0).mean()), float((~nz.any(1)).mean()), float(s.max())]
        out.append(r)
    ids=np.memmap(os.environ["CAP"]+f"/blk_{l}.ids.bin",np.uint16,"r"); return l,out,np.bincount(ids,minlength=512)[:512].tolist(),int(len(ids)//10)
if __name__=="__main__":
    print([k for k in wm if k.startswith("layers.5.") and ".experts." not in k][:20],flush=True)
    with ProcessPoolExecutor(7) as p: R=list(p.map(one,MOE))
    json.dump(R,open("scan.json","w"))
    for l,o,u,n in R:
        a=np.array(o); u=np.array(u); z=(a[:,0]==0)|(a[:,4]==0); print("L",l,"w1 zero",int((a[:,0]==0).sum()),"w2 zero",int((a[:,4]==0).sum()),"either",int(z.sum()),"nonzero-byte share w1 min/median",round(a[:,0].min(),4),round(float(np.median(a[:,0])),3),"zero rows w1/w2 mean",round(a[:,2].mean(),4),round(a[:,6].mean(),4),"| picks: zero experts",round(u[z].sum()/n,4) if z.any() else "-","a token; never picked",int((u==0).sum()),"min",int(u.min()),flush=True)
