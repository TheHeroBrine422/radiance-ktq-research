# speedsum.py -- (box2, run in /hero/q27/w509) medians of speed/*.jsonl and where the latent arm's KL sits (needs an/an.json)
import json,glob,os,statistics as st,numpy as np
for f in sorted(glob.glob("speed/*.done")):
    t=os.path.basename(f)[:-5]; R=[json.loads(l) for l in open(f"speed/{t}.jsonl")]
    o=[t]
    for c,k in (("dec:1","step_ms"),("dec:8","step_ms"),("pf:8192","tok_s")):
        r=[x for x in R if x["cell"]==c and x.get(k)]; v=[x[k] for x in r]; s=f"{c} {st.median(v):.3f} [{min(v):.3f}-{max(v):.3f}]"
        if k=="step_ms": s+=" acc %.2f"%st.median([x["acc_len"] for x in r])
        o.append(s)
    o.append("load %.0f"%st.median([x["load1"] for x in R])); print(*o, sep=" | ")
a=json.load(open("an/an.json")); cat=a["category"]; use=[i for i,c in enumerate(a["cnt"]) if c>0]
b=np.array(a["arms"]["base"]["n"]["docsum"]); l=np.array(a["arms"]["latent"]["n"]["docsum"]); d=l-b; o=np.argsort(d)[::-1]
print("latent-base: total %.1f, top1 %.1f top5 %.1f"%(d.sum(), d[o[0]], d[o[:5]].sum()), [(cat[use[i]], int(a["cnt"][use[i]]), round(float(b[i]),2), round(float(l[i]),2)) for i in o[:5]])
