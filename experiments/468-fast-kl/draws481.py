#!/usr/bin/env python3
"""draws481.py (box2, CPU): D2doc with one label draw at a time, per frozen level: how much of its error is the draw?"""
import json, sys, numpy as np
R=json.load(open('store/B/rows.json')); off=np.asarray(R['offsets']); G=np.nonzero(np.array(R['part'])=='G')[0]; kl=np.add.reduceat(np.load('store/B/klrow.npy').astype(np.float64),off[:-1])[G].sum()
L=lambda n: sum(np.load(f's/B/{n}/L{l:02d}.npz')['s'].astype(np.float64) for l in range(24))
P=L('__point'); out={}
for n in sys.argv[1].split(','):
    D=np.add.reduceat(L(n)-P,off[:-1],axis=1)[:,G]; d1=100*D[2].sum()/kl; q=[100*.5*(D[k]**2).sum()/kl for k in (0,1)]; top=np.sort((D[:2]**2).sum(0)*.25*100/kl)[::-1]
    out[n]=[d1,*q]; print(f'{n}: D1 {d1:+.3f}  second order draw 1 {q[0]:.3f} draw 2 {q[1]:.3f}  largest document {top[0]:.3f} of {top.sum():.3f}',flush=True)
v=np.array(list(out.values())); print('relative sd between draws of the second-order term', float(np.sqrt(np.mean(((v[:,1]-v[:,2])/(v[:,1]+v[:,2]))**2)*2)))
