# hipair490.py DIR K,K..: paired differences at the high rates from hi490.py ring files
import json,math,random,sys,glob
D=sys.argv[1]; g=lambda a,b:-math.log(a/b,4)
def L(a,K):
    d={}
    for f in glob.glob(f"{D}/{a.replace(' ','_')}@{K}@4040@*"):
        r=json.load(open(f))["res"][0]["D"]; d[int(f.split("@")[3].split(".")[0])]=sum(r)/len(r)
    return d
def ci(a,b):
    k=sorted(set(a)&set(b)); u=[(a[i],b[i]) for i in k]; r=random.Random(1); f=lambda q:g(sum(x for x,_ in q),sum(y for _,y in q)); s=sorted(f([r.choice(u) for _ in u]) for _ in range(2000)); return "%+.4f [%+.4f, %+.4f] n%d"%(f(u),s[50],s[1949],len(k))
for K in sys.argv[2].split(","):
    A={a:L(a,K) for a in ("mad L16","cub L16","mad L20","pkb 9b L20","n8 2ec5c L20","pkb 9b L20 no mask")}
    for a,b in (("pkb 9b L20","n8 2ec5c L20"),("pkb 9b L20","mad L20"),("pkb 9b L20","cub L16"),("n8 2ec5c L20","mad L20"),("cub L16","mad L20"),("pkb 9b L20 no mask","cub L16"),("pkb 9b L20 no mask","mad L20")):
        if A[a] and A[b]: print(K,a,"over",b,ci(A[a],A[b]))
