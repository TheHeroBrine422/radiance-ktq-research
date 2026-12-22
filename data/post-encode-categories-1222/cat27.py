import json,random,math
from collections import defaultdict
C=json.load(open('/tmp/cat27/cats.json')); D='/var/tmp/ktqar-pe/reads27/'
def L(a,s): return {d['i']:(d['kl_sum'],d['rows'],d['tokens']) for d in json.load(open(f'{D}{a}/eval-{s}.json'))['docs']}
F,T=L('root','klF'),L('root','klT'); print('overlap',len(set(F)&set(T)),'| klT rows',sum(v[1] for v in T.values()),'agentic share',sum(v[1] for i,v in T.items() if C[i][0]=='agentic'))
R=random.Random(1)
for arm in ('r0013','r13g05'):
    a={**L(arm,'klF'),**L(arm,'klT')}; b={**F,**T}
    X=defaultdict(list)
    for i in a:
        c,s=C[i]; X[c if c in('tools','agentic') else 'rest'].append((b[i][0],a[i][0],a[i][1],i))
        if c in('tools','agentic'): X[c+'/'+s].append((b[i][0],a[i][0],a[i][1],i))
    print(arm)
    for c,v in sorted(X.items()):
        f=lambda w:100*(sum(x[1] for x in w)/sum(x[0] for x in w)-1); bs=sorted(f([v[R.randrange(len(v))] for _ in v]) for _ in range(1000)); ml=[math.log(x[1]/x[0]) for x in v if x[0]>0]; m=sum(ml)/len(ml); se=(sum((q-m)**2 for q in ml)/max(1,len(ml)-1)/len(ml))**.5
        print('  %-34s docs %3d rows %6d KL/row root %.4f  %+.2f [%+.2f, %+.2f] meanlog %+.1f +- %.1f  worse %d'%(c,len(v),sum(x[2] for x in v),sum(x[0] for x in v)/sum(x[2] for x in v),f(v),bs[50],bs[949],100*m,100*se,sum(q>0 for q in ml)))
