# loss490.py: paired loss of fewer search paths against 2^18, from the ring files r/ (path below)
import json,glob,math,random,os
R="/tmp/w490/f/r/"; g=lambda a,b:-math.log(a/b,4)
def load(L,lm,arm,K,n=384):
    d={}
    for i in range(0,n,8):
        p=f"{R}p3.L{L}M{lm}-{arm}@{K}@{i}"
        if not os.path.exists(p): return None
        d[i]=json.load(open(p))["res"][0]["D"][0]
    return d
def ci(a,b):
    r=random.Random(1); u=[(a[i],b[i]) for i in a]; f=lambda q:g(sum(x for x,_ in q),sum(y for _,y in q)); s=sorted(f([r.choice(u) for _ in u]) for _ in range(2000)); return f(u),(s[1949]-s[50])/2
for L in (20,24):
    print("L",L,"loss against the same code with 2^18 paths, 384 paired tiles (+- half CI)")
    for arm in ("uu","pkb","mad"):
        for K in ("2","2.5","3","4"):
            e=load(L,18,arm,K); o=[]
            for lm in (14,15,16,17):
                d=load(L,lm,arm,K); o.append("-" if not d or not e else "%+.4f+-%.4f"%ci(d,e))
            print("  ",arm,"K",K," ".join(o))
