import time, math, torch, numpy as np
from ktqar.wsp import fwsp, kl as klmod
from ktqar.wsp.batch import groups, kwargs
from ktqar.wsp.levelio import FINAL_NORM
T0=time.time(); BF=torch.bfloat16
FD_DEADLINE=260
def P(*a): print(f"[{time.time()-T0:.0f}s]",*a,flush=True)
class Fast:
    def __init__(s,ws,docs,T):
        s.ws=ws; m=ws.model; g=ws.gold; s.dev=m.devs[-1]; s.B=[]; ids=[g.ids(i,0,min(g.ntok(i),T)) for i in docs]; tid=[];tl=[];pt=[];rd=[]
        for ix in groups([len(t) for t in ids]):
            L=-(-max(len(ids[i]) for i in ix)//64)*64; x=torch.zeros(len(ix),L,m.head.shape[1],dtype=BF,device=s.dev); f=[]
            for b,i in enumerate(ix):
                x[b,:len(ids[i])]=m.embed(ids[i])[0].to(BF); j,r=g.scored(docs[i],0,len(ids[i]))
                if not len(j): continue
                f.append(torch.from_numpy(np.asarray(j)).to(s.dev).long()+b*L); a,bb,c=g.targets(r,s.dev); tid.append(a);tl.append(bb);pt.append(c);rd+= [i]*len(j)
            if f: s.B.append((x,torch.cat(f)))
        s.tid,s.tl,s.pt=torch.cat(tid),torch.cat(tl),torch.cat(pt); s.rd=torch.tensor(rd,device=s.dev); s.R=len(rd); s.nd=len(docs)
    @torch.no_grad()
    def run(s,l0=0,cache=None,keep=False,taps=()):
        """final pre-norm rows at scored positions; taps: {(l,sub)} outputs at scored rows"""
        m=s.ws.model; out=[]; C=[[] for _ in s.B]; Y={t:[] for t in taps}
        cur={}; hd=[m.layers[l].get_submodule(q).register_forward_hook(lambda mod,i,o,k=(l,q):cur.__setitem__(k,o.detach())) for l,q in taps]
        try:
            for bi,(x0,f) in enumerate(s.B):
                x=x0 if cache is None else cache[bi][l0]
                for l in range(l0,m.NL):
                    if keep: C[bi].append(x)
                    x=m.layers[l](x,**kwargs(m,x,s.dev))
                out.append(x.reshape(-1,x.shape[-1])[f])
                for t in taps: Y[t].append(cur[t].reshape(-1,cur[t].shape[-1])[f].to(BF))
                cur.clear()
        finally:
            for h in hd: h.remove()
        H=torch.cat(out)
        if keep or taps: return H,C,{t:torch.cat(v) for t,v in Y.items()}
        return H
    def norm(s,H):
        x=H.float(); rms=(x.pow(2).mean(-1,keepdim=True)+1e-6).sqrt(); gain=s.ws.get_norm_gain(FINAL_NORM).to(x.device); return x/rms*gain,x/rms,rms,gain
    @torch.no_grad()
    def kl(s,H):
        h=s.norm(H)[0].to(BF); W=s.ws.model.head
        k=torch.cat([klmod.chunk_kl(h[c:c+1024],W,s.tid[c:c+1024],s.tl[c:c+1024],s.pt[c:c+1024],per_row=True) for c in range(0,s.R,1024)]).double()
        return torch.zeros(s.nd,dtype=torch.float64,device=s.dev).index_add_(0,s.rd,k).cpu().numpy(), float(k.sum()/s.R)
    @torch.no_grad()
    def grad(s,H,ntop=24,ntail=8):
        """per row: g = dKL/dh (closed form, softmax residual through the head), token subset S and its weights for the Fisher metric"""
        h=s.norm(H)[0].to(BF); W=s.ws.model.head; G=[];S=[];Q=[]; torch.manual_seed(0)
        for c in range(0,s.R,1024):
            p=torch.softmax((h[c:c+1024]@W.T).float(),-1); ti=s.tid[c:c+1024]; tp=s.tl[c:c+1024].exp(); pt=s.pt[c:c+1024].clamp_min(0)
            Zt=tp.sum(1)+pt; qt=(1-p.gather(1,ti).sum(1)).clamp_min(1e-6)
            v,i=p.topk(ntop,-1); rest=p.scatter(1,i,0.); tm=rest.sum(1)
            j=torch.multinomial(rest+1e-12,ntail,replacement=True)
            S.append(torch.cat([i,j],1)); q=torch.cat([v,(tm/ntail)[:,None].expand(-1,ntail)],1); Q.append(q/q.sum(1,keepdim=True))
            r=p*(1-(pt/Zt)/qt)[:,None]; r.scatter_(1,ti,p.gather(1,ti)-tp/Zt[:,None]); G.append((r.to(torch.float32)@W.float()) )
        return torch.cat(G),torch.cat(S),torch.cat(Q)
def cmp(P0,P1,k0,k1): q=P1/np.maximum(P0,1e-9); q=q[P0>0]; return f"KL {k1:.5f} ratio {k1/k0:.4f} median-doc {np.median(q):.4f} worse {np.mean(q>1):.3f}"
def cvsolve(H,g,lams,extra=1e-3):
    """H,g: per-fold sums divided by total rows; returns (c, best lam, table)"""
    F=len(g); Ha=sum(H); ga=sum(g); tab=[]
    sol=lambda M,b,lam: -torch.linalg.solve(M+torch.diag(lam*M.diagonal()+ (extra+lam)*M.diagonal().mean()),b)
    for lam in lams:
        e=0
        for f in range(F):
            c=sol(Ha-H[f],ga-g[f],lam); e+=float(g[f]@c+.5*c@(H[f]@c))
        tab.append((lam,round(e,5)))
    lam=min(tab,key=lambda t:t[1])[0]; c=sol(Ha,ga,lam); return c,lam,tab,float(ga@c+.5*c@(Ha@c))
def scale_dirs(v,lim=.3,t=.08):
    v=torch.nan_to_num(v.float()).clamp(-lim,lim); r=float(v.pow(2).mean().sqrt())+1e-9; return (v*min(3.,max(.3,t/r))).clamp(-lim,lim).cpu()
@torch.no_grad()
def suh_dir(ws,taps,keys,lam=.03):
    x=taps[keys[0]].xs; k=x.shape[1]; G=x.T@x; M=torch.zeros(k,k,device=x.device); b=torch.zeros(k,device=x.device)
    for q in keys: tp=taps[q]; V=ws.effective_weight(q,with_suh=True).float(); M+=G*(V@V.T); b+=(V*(x.T@(tp.yl-tp.ys))).sum(1)
    return torch.linalg.solve(M+lam*M.diagonal().mean()*torch.eye(k,device=x.device),b)
def edit(ws):
    m=ws.model; N=ws.n_docs(); small=ws.dev.type=="cpu"; T=128 if small else 384; NL=m.NL
    EV=list(range(0,N,4)); O=[i for i in range(N) if i%4]; n1=len(O)//4 if not small else 2
    D1=O[0::4] if not small else O[:2]; D2=([o for i,o in enumerate(O) if i%4==1] if not small else O[-2:])
    if not small: D1=D1[:64]
    E=Fast(ws,EV if not small else EV[:2],T); he=E.run(); e0,k0=E.kl(he); P("eval rows",E.R,"KL",round(k0,5)); del he
    pre=lambda l,q:f"{m.L}.{l}.{q}"
    wr=lambda l:"linear_attn.out_proj" if m.layer_types[l]=="linear_attention" else "self_attn.o_proj"
    dirs=[]   # (tier,l,name,kind,target,vec)
    # --- lens directions on D1
    A=Fast(ws,D1,T); tp=[(l,q) for l in range(NL) for q in (wr(l),"mlp.down_proj")]
    H,_,Y=A.run(taps=tp); g,S,Q=A.grad(H); hn,u,rms,gain=A.norm(H); gx=(g*gain-u*((g*hn).sum(1,keepdim=True)/u.shape[1]))/rms
    W=m.head; F=torch.zeros(W.shape[1],device=A.dev)
    for c in range(0,A.R,2048):
        w=W[S[c:c+2048]].float(); q=Q[c:c+2048,:,None]; F+=((w-(q*w).sum(1,keepdim=True)).pow(2)*q).sum((0,1))
    F=F/A.R*gain.pow(2)
    for (l,q),y in Y.items():
        y=y.float(); den=F*(y/rms).pow(2).sum(0); v=-(gx*y).sum(0)/(den+.3*den.mean())
        dirs.append((1,l,q+":lens","svh",pre(l,q),scale_dirs(v)))
    del Y,H,g,gx,hn,u,A; torch.cuda.empty_cache() if ws.dev.type=="cuda" else None
    P("lens done")
    # --- local / moment directions on D1
    prop=fwsp.TwinPropagator(ws,D1,T if small else 512)
    for l in range(NL):
        if small and l>3: break
        taps=prop.taps(l); w=wr(l); ln=m.layer_types[l]=="linear_attention"
        for q in (w,"mlp.down_proj"):
            k=pre(l,q); t=taps[k]; n=ws.get_scales(k)[1].numel(); dirs.append((1,l,q+":scalar","svh",k,torch.full((n,),.08)))
            if not (small and "down" in q): dirs.append((1,l,q+":loc","suh",k,scale_dirs(suh_dir(ws,taps,[k]))))
            dirs.append((3,l,q+":o3","svh",k,scale_dirs((t.yt.pow(2).mean(0).sqrt()/t.ys.pow(2).mean(0).sqrt().clamp_min(1e-9)).clamp(.5,2).log())))
        k=pre(l,"mlp.gate_proj"); dirs.append((2,l,"gate:scalar","svh",k,torch.full((ws.get_scales(k)[1].numel(),),.08)))
        rd=[pre(l,"mlp.gate_proj"),pre(l,"mlp.up_proj")]; dirs.append((2,l,"postnorm:loc","norm",f"{m.LP}layers.{l}.post_attention_layernorm.weight",scale_dirs(suh_dir(ws,taps,rd))))
        rd=[k for k in fwsp._keys_in(m,l,None,fwsp.GROUPS[0])]; dirs.append((2,l,"innorm:loc","norm",f"{m.LP}layers.{l}.input_layernorm.weight",scale_dirs(suh_dir(ws,taps,rd))))
        if ln: nm=f"{m.LP}layers.{l}.linear_attn.dt_bias"; dirs.append((2,l,"dt","dt",nm,torch.full_like(ws.get_param(nm),.2)))
        else: nm=f"{m.LP}layers.{l}.self_attn.q_norm.weight"; dirs.append((2,l,"qnorm","norm",nm,torch.full_like(ws.get_norm_gain(nm),.08)))
        prop.advance(l)
    del prop,taps; torch.cuda.empty_cache() if ws.dev.type=="cuda" else None
    P("proposals",len(dirs),"drift")
    def cur(kind,t):
        return ws.get_scales(t)[{"suh":0,"svh":1}[kind]].clone() if kind in("suh","svh") else ws.get_norm_gain(t).clone() if kind=="norm" else ws.get_param(t).clone()
    def put(kind,t,base,v):
        if kind=="dt": ws.set_param(t,base+v)
        elif kind=="norm": ws.set_norm_gain(t,base*v.exp())
        else: ws.set_scales(t,**{kind:base*v.exp()})
    # --- finite-difference Gauss-Newton on D2
    B=Fast(ws,D2,T); H,C,_=B.run(keep=True); g,S,Q=B.grad(H); h0=B.norm(H)[0]; _,kb=B.kl(H); fold=(torch.arange(B.R,device=B.dev) if small else B.rd)%3; P("FD rows",B.R,"KL",round(kb,5))
    dirs.sort(key=lambda d:(d[0],-d[1])); done=[];gr=[];AA=[]; sq=Q.sqrt()
    for a,d in enumerate(dirs):
        if small and a%8: continue
        if not small and time.time()-T0>FD_DEADLINE: P("deadline at",a,"of",len(dirs)); break
        _,l,nm,kind,t,v=d; base=cur(kind,t); put(kind,t,base,v); h1=B.norm(B.run(l,C))[0]; put(kind,t,base,v*0); dh=h1-h0
        gg=(g*dh).sum(1); gr.append(torch.stack([gg[fold==f].sum() for f in range(3)])/B.R)
        dz=torch.cat([torch.bmm(W[S[c:c+4096]].float(),dh[c:c+4096,:,None])[...,0] for c in range(0,B.R,4096)]); dz=dz-(Q*dz).sum(1,keepdim=True)
        AA.append((sq*dz).half()); done.append(d)
    P("dirs measured",len(done)); X=torch.stack(AA); Hf=[]
    for f in range(3):
        x=X[:,fold==f].reshape(len(done),-1); M=0
        for c in range(0,x.shape[1],200000): y=x[:,c:c+200000].float(); M=M+y@y.T
        Hf.append((M/B.R).double().cpu())
    Gf=[torch.stack(gr)[:,f].double().cpu() for f in range(3)]; c,lam,tab,pr=cvsolve(Hf,Gf,[.03,.1,.3,1,3,10]); P("CV",tab,"lam",lam,"in-sample pred",round(pr,5))
    tot=sum(Gf); hd=sum(Hf).diagonal()
    for fam in sorted({d[2] for d in done}):
        ii=[i for i,d in enumerate(done) if d[2]==fam]; print(fam,"solo gain %.5f"%float((tot[ii]**2/hd[ii]/2).sum()),"c:",{done[i][1]:round(float(c[i]),2) for i in ii})
    del X,AA,C; bases={(d[3],d[4]):cur(d[3],d[4]) for d in done}
    def app(al):
        acc={}
        for i,d in enumerate(done): acc[(d[3],d[4])]=acc.get((d[3],d[4]),0)+al*float(c[i])*d[5]
        for k,v in acc.items(): put(k[0],k[1],bases[k],v.clamp(-.6,.6))
    res=[]
    for al in (1.0,.6):
        app(al); p1,k1=E.kl(E.run()); res.append((k1,al)); P("GN alpha",al,"held-out",cmp(e0,p1,k0,k1)); 
    best=min(res+[(k0,0.)]); app(best[1]); P("applied",best)
    del B; torch.cuda.empty_cache() if ws.dev.type=="cuda" else None
    # --- exact last-stage Gauss-Newton: final norm gain + layer-23 down svh
    Z=Fast(ws,O if not small else O[:2],T); tk=(NL-1,"mlp.down_proj"); H,_,Y=Z.run(taps=[tk]); y=Y[tk]; g,S,Q=Z.grad(H,12,4); hn,u,rms,gain=Z.norm(H); n=W.shape[1]; fold=(torch.arange(Z.R,device=Z.dev) if small else Z.rd)%3
    HH=[torch.zeros(2*n,2*n,device=Z.dev) for _ in range(3)]; gg=[torch.zeros(2*n,device=Z.dev) for _ in range(3)]
    for c0 in range(0,Z.R,1024):
        s=slice(c0,c0+1024); w=W[S[s]].float(); q=Q[s][:,:,None]; w=(w-(q*w).sum(1,keepdim=True))*q.sqrt(); yy=(y[s].float()/rms[s]); zz=torch.bmm(w,hn[s][:,:,None])
        ft=torch.cat([w*hn[s][:,None],yy[:,None]*(w*gain-u[s][:,None]*zz/n)],2); gt=torch.cat([g[s]*hn[s],yy*(g[s]*gain-u[s]*(g[s]*hn[s]).sum(1,keepdim=True)/n)],1)
        for f in range(3):
            i=fold[s]==f; x=ft[i].reshape(-1,2*n); HH[f]+=x.T@x/Z.R; gg[f]+=gt[i].sum(0)/Z.R
    P("last-stage rows",Z.R); c,lam,tab,pr=cvsolve([h.double() for h in HH] if small else HH,[v.double() for v in gg] if small else gg,[.03,.1,.3,1,3]); c=c.float().cpu(); P("CV",tab,"lam",lam,"pred",round(pr,5),"rms c",float(c[:n].pow(2).mean().sqrt()),float(c[n:].pow(2).mean().sqrt()))
    k=pre(NL-1,"mlp.down_proj"); b1,b2=cur("norm",FINAL_NORM),cur("svh",k); pa,ka=E.kl(E.run()); res=[]
    def ap2(al): put("norm",FINAL_NORM,b1,(1+al*c[:n]).clamp(.5,2).log()); put("svh",k,b2,(1+al*c[n:]).clamp(.5,2).log())
    for al in (1.,.6): ap2(al); p1,k1=E.kl(E.run()); res.append((k1,al)); P("last alpha",al,"vs start",cmp(e0,p1,k0,k1))
    best=min(res+[(ka,0.)]); ap2(best[1]); P("applied",best)
