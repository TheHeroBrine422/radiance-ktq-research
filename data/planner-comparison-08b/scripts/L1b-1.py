import time, math, numpy as np, torch
from ktqar.wsp import fwsp
from ktqar.wsp.batch import groups, pad, kwargs
BF=torch.bfloat16
NDOC,NTOK,LOOP,MAXRUN,K,OFF=60,400,240,310,64,0
def edit(ws):
    t0=time.time(); N=ws.n_docs(); val=list(range(3,N,8)); g=ws.gold; m=ws.model; dev=ws.dev
    pool=[i for i in range(N) if i%4!=3]; docs=[pool[(int(j*len(pool)/NDOC)+OFF)%len(pool)] for j in range(NDOC)]
    base={}
    def rd(tag):
        r=ws.kl(val,1024); c=np.asarray(r["per_doc"]["kl_sum"]); base.setdefault("b",c); q=c/base["b"]
        print(f"{tag:20s} ratio {c.sum()/base['b'].sum():.4f} med {np.median(q):.4f} worse {(q>1).mean():.2f} t={time.time()-t0:.0f}",flush=True); return c.sum()/base['b'].sum()
    rd("base")
    # ---- directions from one twin walk
    P=[]  # (priority, layer, name, [(key,side,dir)])
    prop=fwsp.TwinPropagator(ws,pool[4::10],800); nrm=lambda a:a.pow(2).mean(0).sqrt().clamp_min(1e-9)
    ce=lambda d:(d.clamp(-.4,.4)-d.clamp(-.4,.4).mean()).cpu()
    with torch.no_grad():
        for l in range(m.NL):
            tp=prop.taps(l); pre=f"{m.L}.{l}."; lin=m.layer_types[l]=="linear_attention"
            out=pre+("linear_attn.out_proj" if lin else "self_attn.o_proj"); dn=pre+"mlp.down_proj"; ga=pre+"mlp.gate_proj"; up=pre+"mlp.up_proj"
            S=lambda pr,nm,*k:P.append((pr,l,nm,[(x,"svh",1.0) for x in k],0.12))
            S(0,"s.out",out); S(0,"s.down",dn); S(0,"s.gate",ga)
            S(0,"s.z" if lin else "s.q",pre+("linear_attn.in_proj_z" if lin else "self_attn.q_proj"))
            if lin: P.append((0,l,"s.dt",[(f"{m.LP}layers.{l}.linear_attn.dt_bias","dt",1.0)],0.15))
            for nm,k in (("out",out),("down",dn)):
                t=tp[k]; ys,yt=t.ys,t.yt
                P.append((1,l,f"mom.{nm}",[(k,"svh",ce((nrm(yt)/nrm(ys)).log()))],2.0))
                ls=((ys*yt).sum(0)/ys.pow(2).sum(0)).clamp(.3,2.0).log()
                P.append((3,l,f"ls.{nm}",[(k,"svh",ce(ls))],1.0))
                P.append((2,l,f"min.{nm}",[(k,"suh",ce((nrm(t.xt)/nrm(t.xs)).log()))],2.0))
                del ys,yt
            P.append((2,l,"mom.gate",[(ga,"svh",ce((nrm(tp[ga].yt)/nrm(tp[ga].ys)).log()))],2.0))
            P.append((4,l,"mom.up",[(up,"svh",ce((nrm(tp[up].yt)/nrm(tp[up].ys)).log()))],2.0))
            del tp; prop.advance(l)
    del prop; torch.cuda.empty_cache() if dev.type=="cuda" else None
    P.sort(key=lambda p:p[0]); print("params",len(P),f"t={time.time()-t0:.0f}",flush=True)
    # ---- the evaluation set
    ids=[g.ids(i,0,min(g.ntok(i),NTOK)) for i in docs]; bat=groups([len(x) for x in ids])
    h0=[m.embed(x)[0].to(BF) for x in ids]; X0=[pad(h0,ix,dev) for ix in bat]
    sel=[];tid=[];tlp=[];fold=[]
    for bi,ix in enumerate(bat):
        rr=[]
        for b,i in enumerate(ix):
            j,r=g.scored(docs[i],0,len(ids[i]))
            if not len(j): continue
            a,lp,_=g.targets(r,dev); rr.append(torch.from_numpy(j).to(dev)+b*X0[bi].shape[1]); tid.append(a[:,:K]); tlp.append(lp[:,:K]); fold.append(torch.full((len(j),),i%5,device=dev))
        sel.append(torch.cat(rr) if rr else torch.zeros(0,dtype=torch.long,device=dev))
    tid,tlp,fold=map(torch.cat,(tid,tlp,fold)); R=len(tid)
    mass=torch.zeros(m.head.shape[0],device=dev).index_add_(0,tid.flatten(),tlp.exp().flatten())
    V=mass.topk(16384).indices; lut=torch.full((len(mass),),-1,device=dev); lut[V]=torch.arange(len(V),device=dev)
    loc=lut[tid]; ok=loc>=0; loc=loc.clamp_min(0); E=m.head[V].float()
    p=tlp.exp()*ok; pt=torch.cat([p,(1-p.sum(1,keepdim=True)).clamp_min(0)],1)
    nid=m.LP; fg=ws.get_norm_gain([n for n in ws.norm_names() if ".layers." not in n][0]).to(dev)
    @torch.no_grad()
    def cells(X,l0,store=None):
        hs=[]
        for bi,x in enumerate(X):
            kw=kwargs(m,x,dev)
            for l in range(l0,m.NL):
                if store is not None: store[l].append(x)
                x=m.layers[l](x,**kw)
            hs.append(x.reshape(-1,x.shape[-1])[sel[bi]])
        h=torch.cat(hs).float(); h=h/(h.pow(2).mean(1,keepdim=True)+1e-6).sqrt()*fg; out=[]
        for c in range(0,R,4096):
            z=h[c:c+4096]@E.T; a=z.gather(1,loc[c:c+4096]); a=torch.where(ok[c:c+4096],a,torch.full_like(a,-1e4))
            out.append(torch.cat([a,torch.logsumexp(z.scatter(1,loc[c:c+4096],-1e4),1,keepdim=True)],1))
        return torch.cat(out)
    store=[[] for _ in range(m.NL)]; z0=cells(X0,0,store); q=torch.softmax(z0,1)
    kl0=(pt*(pt.clamp_min(1e-12).log()-q.clamp_min(1e-12).log())).sum(1)
    print("rows",R,"tokens",sum(map(len,ids)),"subset kl",float(kl0.mean()),f"t={time.time()-t0:.0f}",flush=True)
    def put(edits,live=True):  # {(key,side): log-delta}
        for (k,s),d in edits.items():
            if s=="dt": ws.set_param(k,dt0[k]+d); continue
            su,sv=S0[k]; v=(sv if s=="svh" else su)*(d.exp() if torch.is_tensor(d) else math.exp(d))
            (m.set_scales_live(k,**{s:v}) if live else ws.set_scales(k,**{s:v}))
    S0={};dt0={}
    for _,_,_,e,_ in P:
        for k,s,_d in e:
            if s=="dt": dt0[k]=ws.get_param(k).clone()
            else: S0[k]=tuple(t.clone() for t in ws.get_scales(k))
    J=[];G=[];used=[];sq=q.sqrt(); t1=time.time()
    for prm in P:
        if time.time()-t1>LOOP: break
        _,l,nm,e,eps=prm
        put({(k,s):eps*d for k,s,d in e}); a=(cells(store[l],l)-z0)/eps; put({(k,s):0.0*d for k,s,d in e})
        a=torch.where(torch.cat([ok,torch.ones_like(ok[:,:1])],1),a,torch.zeros_like(a)); a=a-(q*a).sum(1,keepdim=True)
        G.append(torch.zeros(5,device=dev).index_add_(0,fold,((q-pt)*a).sum(1)).double()); J.append((sq*a).half()); used.append(prm)
    print("done params",len(used),f"t={time.time()-t0:.0f}",flush=True)
    G=torch.stack(G,1); n=len(used); H=torch.zeros(5,n,n,dtype=torch.float64,device=dev); fc=torch.stack([(fold==f).sum() for f in range(5)]).double()
    A=torch.stack(J)                       # [n,R,K+1]
    for f in range(5):
        ix=torch.nonzero(fold==f).flatten()
        for c in range(0,len(ix),512): B=A[:,ix[c:c+512]].float().flatten(1); H[f]+=(B@B.T).double()
    del A,J
    U=torch.tensor([0.05 if u[2].startswith("s.") else (0.5 if u[2][:2]!="ls" else 0.3) for u in used],dtype=torch.float64,device=dev)  # prior sd of each coefficient
    sol=lambda H,G,n_,lam:-torch.linalg.solve(H/n_*U[:,None]*U+lam*torch.eye(n,dtype=H.dtype,device=dev),G/n_*U)*U
    best=[]
    for lam in (1e-6,1e-5,3e-5,1e-4,3e-4,1e-3):
        s=0;tr=0
        for f in range(5):
            x=sol(H.sum(0)-H[f],G.sum(0)-G[f],fc.sum()-fc[f],lam); s+=float(G[f]@x+.5*x@H[f]@x)
        x=sol(H.sum(0),G.sum(0),fc.sum(),lam); tr=float(G.sum(0)@x+.5*x@H.sum(0)@x); best.append((s,lam))
        print(f"lam {lam:g}: cv dKL/KL {s/float(kl0.sum()):+.4f} train {tr/float(kl0.sum()):+.4f} |x/sd| {float((x/U).pow(2).mean().sqrt()):.2f}",flush=True)
    for pref in sorted({u[2] for u in used}):   # which classes matter: cv with the class alone
        ii=torch.tensor([i for i,u in enumerate(used) if u[2]==pref],device=dev); lam=min(best)[1]; s=0
        for f in range(5):
            Hh=(H.sum(0)-H[f])[ii][:,ii]/(fc.sum()-fc[f]); u=U[ii]; gg=(G.sum(0)-G[f])[ii]/(fc.sum()-fc[f]); x=-torch.linalg.solve(Hh*u[:,None]*u+lam*torch.eye(len(ii),dtype=H.dtype,device=dev),gg*u)*u; s+=float(G[f][ii]@x+.5*x@H[f][ii][:,ii]@x)
        x=sol(H.sum(0),G.sum(0),fc.sum(),lam)[ii]; print(f"  {pref:9s} n={len(ii)} alone cv {s/float(kl0.sum()):+.4f} coef "+" ".join(f"{used[i][1]}:{float(v):+.3f}" for i,v in zip(ii.tolist(),x)))
    def full(x):
        e={}
        for v,u in zip(x.tolist(),used):
            for k,s,d in u[3]: e[(k,s)]=e.get((k,s),0.0)+v*d
        return e
    x=sol(H.sum(0),G.sum(0),fc.sum(),min(best)[1]); res=[]
    zero={k:v*0 for k,v in full(x).items()}
    for a in (0.6,1.0):
        if time.time()-t0>MAXRUN and res: break
        put(full(x*a),live=False); res.append((rd(f"step {a}"),a))
    r,a=min(res)
    if r>=1: a=0; 
    put(full(x*a) if a else zero,live=False); print("chosen",a,r)
