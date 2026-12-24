"""passes27.py (VM, no card, exploratory, after the jump was read): which of the paid inputs the jump map needs, on paper, priced by the full model of map27.py; paths of the VM scratch."""
import sys; sys.path[:0]=["/workspace/radiance-ktq-research/tools/eval"]
import json,numpy as np,runpy,io,contextlib
sys.argv=['map27.py','/tmp/w481/a27','/tmp/w481/p27/w480','/tmp/w481/jump/x.json']
with contextlib.redirect_stdout(io.StringIO()): m=runpy.run_path('/workspace/forks/radiance-ktq-research-w481/experiments/468-fast-kl/jump/map27.py')
g=m; w,mD,mU,r,VU,VD,smooth,st,RD,solve,gain,hl,L=[g[x] for x in('w','mD','mU','r','VU','VD','smooth','st','RD','solve','gain','hl','L')]; kJ=g['k']; full=g['full']; import dwmap as DM
from scipy.optimize import least_squares
C,b,nb,rk,rc,SH,MENU=[g[x] for x in('C','b','nb','rk','rc','SHRINK','MENU')]
sh=lambda a,c:float(w[a!=c].sum()/w.sum())
print('jump map: moved from DW %.0f %%, bits a weight %.3f'%(100*sh(kJ,mD),(abs(kJ-mD)*w).sum()/w.sum()))
# A: which passes are needed?  start from DW pass only / uniform only / both; with all 58 reads, with only round 1's 29 reads, with no reads (raw prices, cost fixed at 2.8 %)
yA=np.concatenate([[hl(np.log(R[k]/c)) for k in range(29)] for(_,_,R,c) in RD])
def mdl(P,use):
    if use is None: return P/P.sum(),1.0,.028
    def f(v): d=P*np.exp(v[:nb][b]); return np.r_[(np.exp(v[nb])*np.log((rk[use]@d)/(rc[use]@d))+v[nb+1]-yA[use])/.012,v[:nb]/SH,v[nb]/.3,v[nb+1]/.05]
    v=least_squares(f,np.zeros(nb+2)).x; d=P*np.exp(v[:nb][b]); return d/d.sum(),float(np.exp(v[nb])),float(v[nb+1])
Pu,Pd=smooth(VU.sum(1)),smooth(VD.sum(1)/r(mD)); al=np.arange(58); W0=w/w.sum()
print('variant | gain of its map by the full model, without / with cost | weights that differ from the jump map | LOO-free')
for n,P,use in(('both passes, 58 reads (the jump)',(Pu+Pd)/2,al),('DW pass, 58 reads',Pd,al),('uniform pass, 58 reads',Pu,al),('both passes, round 1 reads only',(Pu+Pd)/2,al[:29]),('DW pass, round 1 reads only',Pd,al[:29]),('uniform pass, round 1 reads only',Pu,al[:29]),('both passes, no reads',(Pu+Pd)/2,None),('DW pass, no reads',Pd,None),('no pass, 58 reads (DW2-like, own cost)',W0,al)):
    q=mdl(P,use); k=solve(q[0],q[2]); G=gain(full,k); print(f"{n} | {G[0]:+.2f} / {G[1]:+.2f} | {100*sh(k,kJ):.0f} % | cost {100*q[2]:.1f}")
# further gain from J by the same prices: remaining optimum
D=full[0]; best=solve(D,0); f=lambda a,c:100*np.expm1(np.log((r(a)@D)/(r(c)@D))); print('left after the jump by the same prices: %.2f %% (no cost), whole optimum %.2f vs DW; weights %.0f %%'%(f(best,kJ),f(best,mD),100*sh(best,kJ)))
# seed encode cost
un=len(st); print('units jump != 2.5: %d (%.0f %% w), DW != 2.5: %d (%.0f %%), J != DW units %d (%.0f %%), union distinct (unit,K) of DW and J weights: %.2f x trunk'%((kJ!=2.5).sum(),100*sh(kJ,mU),(mD!=2.5).sum(),100*sh(mD,mU),(kJ!=mD).sum(),100*sh(kJ,mD),1+sh(kJ,mD)))
json.dump({u['name']:float(x) for u,x in zip(st,kJ)},open('/tmp/w481/jump/kJ.json','w'))
