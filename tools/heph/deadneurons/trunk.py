import json,re,numpy as np,torch
from safetensors import safe_open
import os; CK=os.environ["CK"]  # the release folder; wm=json.load(open(CK+"/consolidated.safetensors.index.json"))["weight_map"]; fh={}
g=lambda k:(fh.get(wm[k]) or fh.setdefault(wm[k],safe_open(CK+"/"+wm[k],"pt").__enter__())).get_tensor(k)
ks=sorted([k for k in wm if re.search(r"(shared_experts|feed_forward|mlp)\.w1\.weight$",k)],key=lambda k:int(re.search(r"\d+",k)[0])); print(len(ks),ks[:2])
z=set(int(re.search(r"layers\.(\d+)",k)[1]) for k in wm if k.startswith("layers.")); print("blocks",len(z)); T=D=0
for k in ks:
    a=g(k); b=g(k.replace(".w1.",".w2.")); 
    if a.dtype==torch.uint8 or b.dtype==torch.uint8: print(k,a.dtype,a.shape); continue
    u=(a.float()**2).sum(1).double().numpy(); d=(b.float()**2).sum(0).double().numpy()
    if len(u)!=len(d): print(k,a.shape,b.shape,"?"); continue
    ru,rd=u/np.median(u[u>0]),d/np.median(d[d>0]); p=ru*rd; dead=(ru<1e-4)|(rd<1e-4); T+=len(u); D+=dead.sum(); print(k.replace(".w1.weight","").ljust(28),str(a.dtype)[6:],tuple(a.shape),"dead",int(dead.sum()),f"{100*dead.mean():.2f} %","halves",int(dead[:len(u)//2].sum()),int(dead[len(u)//2:].sum()),"product<1e-3",f"{100*(p<1e-3).mean():.2f} %",flush=True)
print("all",D,"of",T,D/T)
