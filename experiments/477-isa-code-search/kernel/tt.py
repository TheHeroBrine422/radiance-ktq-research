import json,collections,math,sys
"""tt.py FILE..: time ratios to the first mad library, geometric mean over shapes and passes; +- half the spread of the passes; mad_same = the noise"""
R=collections.defaultdict(dict); V=[]
for f in sys.argv[1:]:
    for l in open(f):
        j=json.loads(l); R[j["path"],j["T"],j["K"],j["shape"],f+str(j["pass"])][j["v"]]=j["us"]
        if j["v"] not in V: V.append(j["v"])
V.remove("mad"); O=["gemv","nt","i8","wdec8","prefill"]; ks=sorted({k[2] for k in R})
print("| path, rows | K | "+" | ".join(V)+" |\n|"+"---|"*(len(V)+2))
for p,T in sorted({k[:2] for k in R},key=lambda x:(O.index(x[0]),x[1])):
    for K in ks:
        o=[]; ps=sorted({k[4] for k in R})
        for v in V:
            per=[sum(q)/len(q) for q in [[math.log(R[k][v]/R[k]["mad"]) for k in R if k[:3]==(p,T,K) and k[4]==s and v in R[k]] for s in ps] if q]
            o.append(f"{math.exp(sum(per)/len(per)):.3f} ({(max(per)-min(per))/2:.3f})")
        print(f"| {p} {T} | {K:g} | "+" | ".join(o)+" |")
