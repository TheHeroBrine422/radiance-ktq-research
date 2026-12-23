import json,sys,numpy as np
S="/hero/q27/w500/slices/"; R="/hero/q27/w500/reads/"; out={}
for s in ("L27","A27"):
    m=json.load(open(f"{S}{s}/kld.json")); o=np.fromfile(f"{S}{s}/gen.u8",np.uint8)>0; g=np.fromfile(f"{S}{s}/gen.u8.model",np.uint8)>0; d=np.concatenate([np.full(x["tokens"]-1-x["score_from"],i) for i,x in enumerate(m["docs"])]); assert len(d)==len(g)
    d,g=d[o],g[o]
    out[s]={"docs":[{"source":x["source"],"group":x["group"],"category":x["category"],"tokens":x["tokens"],"rows":int(g[d==i].sum())} for i,x in enumerate(m["docs"])],"arms":{}}
    for a in (["root","r13g05","w460stack"]+(["stage-s0002"] if s=="L27" else [])):
        k=np.load(f"{R}{a}.{s}.rows.npy"); print(s,a,k.shape,k.dtype,file=sys.stderr); k=k if k.ndim==1 else k[:,0]
        out[s]["arms"][a]=np.bincount(d,weights=np.where(g,k,0),minlength=len(m["docs"])).tolist() if len(k)==len(g) else [len(k)]
b=json.load(open("/hero/q27/w464/data/kl464B.json")); m=json.load(open("/data/q27/challenge/golden/calib/kld.json"))["docs"]; out["klB_tokens"]=[m[i]["tokens"] for i in b]; print(list(m[0]),file=sys.stderr)
print(json.dumps(out))
