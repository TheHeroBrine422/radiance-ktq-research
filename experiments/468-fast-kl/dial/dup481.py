#!/usr/bin/env python3
"""dup481.py (box2, CPU, after toolset481.py): documents of the loop's sets that are near-copies of a document of w480's judge slice J (same public prompt), by shared 8-token runs that occur in at most 3 documents.
Share >= 0.3 of the shorter one: removed from ts/*.jsonl (list with shares: ts/drop.json)."""
import json,collections
import numpy as np
def sh(t): return {tuple(t[i:i+8]) for i in range(len(t)-7)}
R=[]
for s,f in(("hermes","ts/hermes.jsonl"),("glaive","ts/glaive.jsonl"),("own","ts/own.jsonl"),("agentic","ts/agentic.jsonl"),("text","dial/text.jsonl")):
    for l in open("/hero/q27/w481/"+f): d=json.loads(l); R.append((s,d["doc"],d["tokens"]))
p="/hero/q27/w480/data/J"; T=np.fromfile(p+"/tokens.i32",np.int32); o=0; J=[]
for i,d in enumerate(json.load(open(p+"/kld.json"))["docs"]): J.append((d["source"],i,T[o:o+d["tokens"]].tolist())); o+=d["tokens"]
A=[sh(x[2]) for x in R]; B=[sh(x[2]) for x in J]; df=collections.Counter(q for s in A+B for q in s)
A=[{q for q in s if df[q]<=3} for s in A]; B=[{q for q in s if df[q]<=3} for s in B]; inv=collections.defaultdict(list)
for j,s in enumerate(B):
    for q in s: inv[q].append(j)
drop=[]
for (s,d,t),a in zip(R,A):
    c=collections.Counter(j for q in a for j in inv.get(q,()))
    for j,n in c.most_common(1):
        r=n/max(1,min(len(a),len(B[j])))
        if r>=.1: print(s,d,"J",J[j][1],J[j][0],round(r,2)); r>=.3 and drop.append([s,str(d),J[j][1],J[j][0],round(r,2)])
json.dump(drop,open("/hero/q27/w481/ts/drop.json","w"),indent=0); X={(a[0],a[1]) for a in drop}; assert not any(a[0]=="text" for a in drop)
for s in("hermes","glaive","own","agentic"):
    p=f"/hero/q27/w481/ts/{s}.jsonl"; L=[l for l in open(p) if (s,str(json.loads(l)["doc"])) not in X]; open(p,"w").writelines(L); print(s,len(L),"documents left,",sum(sum(json.loads(l)["gen2"][1:]) for l in L),"scored without empty think blocks")
