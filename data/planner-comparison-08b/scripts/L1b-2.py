import time, numpy as np, torch
from ktqar.wsp.batch import groups, pad, kwargs
BF=torch.bfloat16
NTOK,K,S,LIM,ST=900,32,8,165,2
def edit(ws):
    t0=time.time(); N=ws.n_docs(); val=list(range(3,N,8)); g=ws.gold; m=ws.model; dev=ws.dev
    pool=[i for i in range(N) if i%4!=3]; base={}
    def rd(tag):
        r=ws.kl(val,1024); c=np.asarray(r["per_doc"]["kl_sum"]); base.setdefault("b",c); q=c/base["b"]
        print(f"{tag:26s} ratio {c.sum()/base['b'].sum():.4f} med {np.median(q):.4f} worse {(q>1).mean():.2f} t={time.time()-t0:.0f}",flush=True); return c.sum()/base['b'].sum()
    cur=rd("base"); fn=[n for n in ws.norm_names() if ".layers." not in n][0]; L=m.L
    def step(blocks,docs,lams=(1e-4,1e-3,1e-2)):
        """Fisher-weighted least squares of the output distribution in the given gains, the later layers' residual path taken as identity"""
        torch.manual_seed(0); cap={}; hd=[m.qlin[k].register_forward_hook(lambda mod,i,o,k=k:cap.__setitem__(k,i[0].detach())) for k in blocks if k!="fgain"]
        ids=[g.ids(i,0,min(g.ntok(i),NTOK)) for i in docs]; h0=[m.embed(x)[0].to(BF) for x in ids]; Rr=[];Xs={k:[] for k in blocks if k!="fgain"};T=[];Q=[];Fo=[]
        for ix in groups([len(x) for x in ids]):
            x=pad(h0,ix,dev); kw=kwargs(m,x,dev); W=x.shape[1]; sel=[]
            for ly_ in m.layers: x=ly_(x,**kw)
            for i in ix:
                b=ix.index(i); j,r=g.scored(docs[i],0,len(ids[i]))
                if not len(j): continue
                a,lp,_=g.targets(r,dev); T.append(a[:,:K]); Q.append(lp[:,:K]); sel.append(torch.from_numpy(j).to(dev)+b*W); Fo.append(torch.full((len(j),),i%3,device=dev))
            if not sel: continue
            sel=torch.cat(sel); Rr.append(x.reshape(-1,x.shape[-1])[sel])
            for k in Xs: Xs[k].append(cap[k].reshape(-1,cap[k].shape[-1])[sel])
        for h in hd: h.remove()
        Rr=torch.cat(Rr); Xs={k:torch.cat(v) for k,v in Xs.items()}; tid,tlp,fold=map(torch.cat,(T,Q,Fo)); M=len(tid); H_=Rr.shape[1]
        mass=torch.zeros(m.head.shape[0],device=dev).index_add_(0,tid.flatten(),tlp.exp().flatten()); Vv=mass.topk(16384).indices
        lut=torch.full((len(mass),),-1,device=dev); lut[Vv]=torch.arange(len(Vv),device=dev); loc=lut[tid]; ok=loc>=0; loc=loc.clamp_min(0); E=m.head[Vv].float()
        fg=ws.get_norm_gain(fn).to(dev); VT={k:ws.effective_weight(k,with_suh=True).float().T for k in Xs}
        dims=[H_ if k=="fgain" else VT[k].shape[1] for k in blocks]; n=sum(dims)
        Hs=torch.zeros(3,n,n,device=dev); Gs=torch.zeros(3,n,dtype=torch.float64,device=dev); kl=0.
        for f in range(3):
            fi=torch.nonzero(fold==f).flatten()
            for c in range(0,len(fi),1000):
                ii=fi[c:c+1000]; r=Rr[ii].float(); C=len(ii); rms=(r.pow(2).mean(1,keepdim=True)+1e-6).sqrt(); h=r/rms*fg
                z=h@E.T; o=ok[ii]; lc=loc[ii]; qa=torch.softmax(z,1); q=qa.gather(1,lc)*o; p=tlp[ii].exp()*o
                rest=qa.scatter(1,lc,0.) if bool(o.all()) else qa.scatter(1,torch.where(o,lc,lc[:,:1]),0.)
                qt=rest.sum(1,keepdim=True).clamp_min(1e-9); Et=(rest@E)/qt; pt=(1-p.sum(1,keepdim=True)).clamp_min(0)
                q=torch.cat([q,qt],1); p=torch.cat([p,pt],1); Ec=torch.cat([E[lc],Et[:,None]],1)
                kl+=float((p*(p.clamp_min(1e-12).log()-q.clamp_min(1e-12).log())).sum())
                Ec=Ec-(q[...,None]*Ec).sum(1,keepdim=True)
                sg=torch.randint(0,2,(C,S,K+1),device=dev).float()*2-1; sg/=S**.5
                vec=torch.cat([(sg*q.sqrt()[:,None])@Ec,((q-p)[:,None]@Ec)],1); del Ec      # [C,S+1,H]
                vr=vec*(fg/rms)[:,None]-(vec@h[...,None])*(r/(H_*rms**2))[:,None]
                J=torch.cat([vec*h[:,None] if k=="fgain" else (vr.reshape(-1,H_)@VT[k]).view(C,S+1,-1)*Xs[k][ii].float()[:,None] for k in blocks],2)
                Gs[f]+=J[:,S].sum(0).double(); B=J[:,:S].reshape(-1,n); Hs[f]+=B.T@B
        cnt=torch.stack([(fold==f).sum() for f in range(3)]).double(); res=[]; Ht=Hs.sum(0).double(); Gt=Gs.sum(0); I=torch.eye(n,dtype=torch.float64,device=dev)
        for lam in lams:
            s=0.
            for f in range(3):
                Mf=float(cnt.sum()-cnt[f]); x=-torch.linalg.solve((Ht-Hs[f].double())/Mf+lam*I,(Gt-Gs[f])/Mf).clamp(-.5,.5); s+=float(Gs[f]@x+.5*x@(Hs[f].double()@x))
            res.append((s/kl,lam))
        print(f"   {[b[len(L)+1:] if b!='fgain' else b for b in blocks]} rows {M} kl {kl/M:.4f} cv "+" ".join(f"{l:g}:{s:+.4f}" for s,l in res)+f" t={time.time()-t0:.0f}",flush=True)
        s,lam=min(res); x=-torch.linalg.solve(Ht/M+lam*I,Gt/M).clamp(-.5,.5).float()
        return dict(zip(blocks,x.split(dims)))
    def put(x,a,old):
        for k,v in x.items():
            if k=="fgain": ws.set_norm_gain(fn,old[k]*(1+a*v.cpu()))
            else: ws.set_scales(k,suh=old[k]*(1+a*v.cpu()))
    plan=[["fgain",f"{L}.23.mlp.down_proj"],[f"{L}.22.mlp.down_proj"],[f"{L}.23.self_attn.o_proj",f"{L}.22.linear_attn.out_proj"],[f"{L}.21.mlp.down_proj"],[f"{L}.20.mlp.down_proj"]]
    for si,bl in enumerate(plan):
        if time.time()-t0>LIM-25: break
        x=step(bl,pool[si%ST::ST]); torch.cuda.empty_cache() if dev.type=="cuda" else None
        old={k:(ws.get_norm_gain(fn) if k=="fgain" else ws.get_scales(k)[0]).clone() for k in bl}
        print("   rms delta",[round(float(v.pow(2).mean().sqrt()),4) for v in x.values()]); rs=[]
        for a in (1.0,0.5):
            put(x,a,old); rs.append((rd(f"  step{si} x{a}"),a))
            if a==1.0 and rs[0][0]<cur-0.004: break
        r,a=min(rs)
        if r<cur-0.0005: put(x,a,old); cur=r
        else: put(x,0.0,old); print("   rejected")
