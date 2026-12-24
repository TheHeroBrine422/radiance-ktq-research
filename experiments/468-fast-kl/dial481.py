import json,numpy as np
R=json.load(open('store/B/rows.json')); off=np.asarray(R['offsets']); part=np.array(R['part'])
print('level',R['level'],'scales',R['scales'])
s=np.stack([np.load(f's/B/__point/L{L:02d}.npz')['s'] for L in range(24)]).astype(np.float64)  # layer, col, T
kl=np.load('store/B/klrow.npy').astype(np.float64); sc=np.load('store/B/scored.npy')
add=lambda v: np.add.reduceat(v,off[:-1],axis=-1)
D=add(s[:,2]); F=add((s[:,:2]**2).sum(1)*.25); K=add(kl); N=add(sc.astype(np.int64))
rng=np.random.default_rng(481)
np.savez('/hero/q27/w481/dial.npz',D=D,F=F,K=K,N=N,part=part)
for p in ('G','GT'):
    ix=np.nonzero(part==p)[0]
    def rep(ix,name):
        d=D[:,ix].sum(1); q=d.reshape(4,6).sum(1)/d.sum(); f=F[:,ix].sum(1); qf=f.reshape(4,6).sum(1)/f.sum()
        print(p,name,len(ix),'share by quarter dial',np.round(100*q,1),' second-order diag',np.round(100*qf,1),' half sum/N %.4f KL %.4f ratio %.2f'%(d.sum()/2/N[ix].sum(),K[ix].sum()/N[ix].sum(),d.sum()/2/K[ix].sum()))
        return d
    d=rep(ix,'all'); rep(ix[::2],'even'); rep(ix[1::2],'odd')
    B=rng.integers(0,len(ix),(2000,len(ix))); S=D[:,ix][:,B].sum(2); q=S.reshape(4,6,-1).sum(1)/S.sum(0); r=S.sum(0)/2/K[ix][B].sum(1)
    print(p,'bootstrap last quarter',np.percentile(100*q[3],[2.5,97.5]).round(1),'q1',np.percentile(100*q[0],[2.5,97.5]).round(1),'ratio',np.percentile(r,[2.5,97.5]).round(2))
    print(p,'per layer',np.round(d/N[ix].sum()*1000,2))
