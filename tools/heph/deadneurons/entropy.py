import json,numpy as np
from safetensors import safe_open
import os; CK=os.environ["CK"]; wm=json.load(open(CK+"/consolidated.safetensors.index.json"))["weight_map"]; fh={}
g=lambda k:(fh.get(wm[k]) or fh.setdefault(wm[k],safe_open(CK+"/"+wm[k],"np").__enter__())).get_tensor(k)
H=lambda c:(lambda p:float(-(p[p>0]*np.log2(p[p>0])).sum()))(c/c.sum())
M=np.arange(16); M[8]=0; rng=np.random.default_rng(0)
for l in (5,9,12,23,36,54,66):
    for m in ("w1","w2"):
        c=np.zeros(16); ctx=np.zeros((8,16)); se=np.zeros(256); ex=[]; mg=np.zeros(17)
        for e in rng.choice(512,12,replace=False):
            w=g(f"layers.{l}.experts.{e}.{m}.weight"); s=g(f"layers.{l}.experts.{e}.{m}.weight_scale"); n=np.empty((w.shape[0],w.shape[1]*2),np.uint8); n[:,0::2]=w&15; n[:,1::2]=w>>4; n=M[n]; c+=np.bincount(n.ravel(),minlength=16)
            q=n.reshape(n.shape[0],-1,32); a=q&7; big=(a>=6).sum(2); b=np.digitize(big,[1,2,3,5,8,12,18]);
            for k in range(8): ctx[k]+=np.bincount(q[b==k].ravel(),minlength=16)
            se+=np.bincount(s.ravel(),minlength=256); 
        h=H(c); hc=sum(ctx[k].sum()*H(ctx[k]) for k in range(8) if ctx[k].sum())/ctx.sum(); p=c/c.sum(); side=3/32
        print(f"L{l} {m}: zeros {100*p[0]:.1f} % | atoms",np.round(100*np.array([p[0]]+[p[i]+p[i+8] for i in range(1,8)]),1),f"| bits a code {h:.3f}, with a class a group {hc:.3f}+{side:.3f} | exponent {H(se):.2f} bits / 32 = {H(se)/32:.3f} (stored .25)",flush=True)
