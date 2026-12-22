import json,random,math,glob
from collections import defaultdict
C=json.load(open('/tmp/cat27/cats.json')); B='/var/tmp/ktqar-pe/'
def L(p): return {d['i']:(d['kl_sum'],d['rows']) for d in json.load(open(p))['docs']}
R=random.Random(1)
def tab(name,a,b,keys=None):
    X=defaultdict(list)
    for i in a:
        if i not in b: continue
        c,s=C[i]; k=c if c=='agentic' else 'tools' if c=='tools' else 'rest'; X[k].append((b[i][0],a[i][0],a[i][1]))
        if c=='tools': X['tools/'+s].append((b[i][0],a[i][0],a[i][1]))
    print(name)
    for c,v in sorted(X.items()):
        f=lambda w:100*(sum(x[1] for x in w)/sum(x[0] for x in w)-1); bs=sorted(f([v[R.randrange(len(v))] for _ in v]) for _ in range(800))
        print('  %-22s docs %4d rows %7d  %+.2f [%+.2f, %+.2f]'%(c,len(v),sum(x[2] for x in v),f(v),bs[40],bs[759]))
r27=lambda d:{k:v for s in ('klF','klT') for k,v in L(f'{B}{d}/eval-{s}.json').items()}
root=r27('reads27/root'); b0=r27('reads27-w460/root-swj-b0'); print('root = b0 max diff',max(abs(root[i][0]-b0[i][0]) for i in root))
tab('27B gate 0.5 alone',r27('reads27-w460/root-swj-g050'),root); tab('27B unshrink+0.5 vs gate 0.5 alone',r27('reads27/r13g05'),r27('reads27-w460/root-swj-g050'))
# 2B: slice doc -> calib doc through the L/TL slice definitions if the read keeps it
p=sorted(glob.glob(B+'reads/TL/root@*.json'))[0]; r=json.load(open(p)); print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in r.items()})
