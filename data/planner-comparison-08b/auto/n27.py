import json,sys,numpy as np
sys.path.insert(0,"/workspace/radiance-ktq-research/tools/eval"); import typical as ty
d=json.load(open("/tmp/w475/r27/s.json")); al={}
for s in ("L27","A27"):
    D=d[s]["docs"]; A={k:np.array(v) for k,v in d[s]["arms"].items() if len(v)==len(D)}; print(s,sorted(A))
    for grp in ("text","glaive","hermes","agentic"):
        k=np.array([x["group"]==grp for x in D])
        for a,b in (("r13g05","root"),("w460stack","r13g05"),("stage-s0002","r13g05")):
            if a in A and b in A:
                x,y=A[a][k],A[b][k]; q=ty.stat([x],[y],boots=400); r=np.log(x[(x>0)&(y>0)]/y[(x>0)&(y>0)]); al.setdefault((grp,a,b),[]).append(r); print(" ",grp,a,"vs",b,q["n"],f"typ {q['hl']:+.2f} [{q['lo']:+.2f},{q['hi']:+.2f}] pooled {q['pooled']:+.2f} sd {100*r.std():.1f}% robust {100*1.4826*np.median(abs(r-np.median(r))):.1f}% half*sqrt(n) {(q['hi']-q['lo'])/2*np.sqrt(q['n']):.1f}")
rng=np.random.default_rng(0)
for q,v in al.items():
    if q[0]!="text": continue
    r=np.concatenate(v)
    for n in (200,400,625,900): h=[100*ty.hl(r[rng.integers(0,len(r),n)]) for _ in range(150)]; print(q,len(r),"n",n,"95% half width",round((np.quantile(h,.975)-np.quantile(h,.025))/2,2))
