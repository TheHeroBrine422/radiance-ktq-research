import time, math, torch, numpy as np
from ktqar.wsp import fwsp, kl as klmod
from ktqar.wsp.batch import groups, kwargs
from ktqar.wsp.levelio import FINAL_NORM
T0=time.time(); BF=torch.bfloat16
FD_DEADLINE=235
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
    m=ws.model; small=ws.dev.type=="cpu"; T=128 if small else 384; NL=m.NL; n=m.head.shape[1]; W=m.head
    EV=list(range(0,400,4)); O=[i for i in range(400) if i%4]
    D2=[o for i,o in enumerate(O) if i%4==2]; D1=[o for i,o in enumerate(O) if i%4!=2]
    if small: EV,D2,D1=EV[:2],D2[:2],[1,2]
    E=Fast(ws,EV,T); e0,k0=E.kl(E.run()); P("eval rows",E.R,"KL",round(k0,5))
    pre=lambda l,q:f"{m.L}.{l}.{q}"
    wr=lambda l:"linear_attn.out_proj" if m.layer_types[l]=="linear_attention" else "self_attn.o_proj"
    B=Fast(ws,D2,T); H,C,_=B.run(keep=True); g,S,Q=B.grad(H); h0=B.norm(H)[0]; _,kb=B.kl(H); P("FD rows",B.R,"KL",round(kb,5))
    M=torch.zeros(n,n,device=B.dev); sq=Q.sqrt()
    for c in range(0,B.R,2048):
        w=W[S[c:c+2048]].float(); q=Q[c:c+2048,:,None]; w=((w-(q*w).sum(1,keepdim=True))*q.sqrt()).reshape(-1,n); M+=w.T@w/B.R
    # same-position mean Jacobian residual after layer l -> final normalised state, regressed on injected noise (forward passes only)
    J={}; torch.manual_seed(1)
    for l in range(NL):
        if small and l not in (0,3,22,23): continue
        if l==NL-1: sd=H.float().pow(2).mean(0).sqrt()*.1; H1=(H.float()+torch.randn_like(H.float())*sd).to(BF); xi=H1.float()-H.float()
        else:
            sd=torch.cat([C[b][l+1].reshape(-1,n)[f] for b,(x,f) in enumerate(B.B)]).float().pow(2).mean(0).sqrt()*.1; C2=[];xi=[]
            for b,(x,f) in enumerate(B.B):
                a=C[b][l+1]; z=(a.float()+torch.randn_like(a.float())*sd).to(BF); C2.append({l+1:z}); xi.append((z.float()-a.float()).reshape(-1,n)[f])
            xi=torch.cat(xi); H1=B.run(l+1,C2)
        dh=B.norm(H1)[0]-h0; z=xi/(sd+1e-9); G=z.T@z; j=torch.linalg.solve(G+.1*G.diagonal().mean()*torch.eye(n,device=z.device),z.T@dh)
        if l%4==3 or l==22: P("J",l,"explained",round(1-float((dh-z@j).pow(2).sum()/dh.pow(2).sum()),3))
        J[l]=j/(sd+1e-9)[:,None]                       # [n in, n final]
    del H1,xi,z,dh
    # second pass on D1: ridge fits of svh / suh of both writers in the propagated KL metric
    A=Fast(ws,D1,T); ga=A.grad(A.run(),4,2)[0]; fo=(torch.arange(A.R,device=A.dev) if small else A.rd)%3; P("direction rows",A.R)
    acc={}; pos=[0]; hd=[]
    def hook(l,q):
        def f(mod,i,o):
            bi=st["b"]; fl=A.B[bi][1]; a0=st["o"][bi]; s=slice(a0,a0+len(fl)); gl=ga[s]@J[l].T; ff=fo[s]
            y=o.detach().reshape(-1,o.shape[-1])[fl].float(); x=i[0].detach().reshape(-1,i[0].shape[-1])[fl].float()
            a=acc.setdefault((l,q),{"yy":0,"xx":0,"gy":[0]*3,"gx":[0]*3}); V=st["V"].get((l,q))
            if V is None: V=st["V"][(l,q)]=ws.effective_weight(pre(l,q),with_suh=True).float()
            a["yy"]=a["yy"]+y.T@y/A.R; a["xx"]=a["xx"]+x.T@x/A.R; py=gl*y; px=(gl@V.T)*x
            for k in range(3): a["gy"][k]=a["gy"][k]+py[ff==k].sum(0)/A.R; a["gx"][k]=a["gx"][k]+px[ff==k].sum(0)/A.R
        return f
    st={"b":0,"V":{},"o":np.concatenate([[0],np.cumsum([len(f) for _,f in A.B])]).tolist()}
    dirs=[]
    # layer blocks keep the 3584 x 3584 Gram matrices small in number
    xs=[x for x,_ in A.B]
    for l in range(NL):
        if l in J:
            for q in (wr(l),"mlp.down_proj"): hd.append(m.layers[l].get_submodule(q).register_forward_hook(hook(l,q)))
        for bi in range(len(xs)): st["b"]=bi; xs[bi]=m.layers[l](xs[bi],**kwargs(m,xs[bi],A.dev))
        for h in hd: h.remove()
        hd.clear()
        if l not in J: continue
        Ml=J[l]@M@J[l].T; msg=[]
        for q in (wr(l),"mlp.down_proj"):
            a=acc.pop((l,q)); V=st["V"].pop((l,q))
            for kind,HH,gg in (("svh",a["yy"]*Ml,a["gy"]),("suh",a["xx"]*(V@Ml@V.T),a["gx"])):
                if small and len(HH)>2000: continue
                big=len(HH)>2000
                if big: d=HH.diagonal(); K=HH+torch.diag(1.*d+1.*d.mean()); c=-torch.linalg.solve(K,sum(gg)); pr=float(sum(gg)@c+.5*c@(HH@c)); lam=1
                else: c,lam,tab,_=cvsolve([HH/3]*3,gg,[.1,.3,1,3,10]); pr=min(t[1] for t in tab)
                dirs.append((1,l,q+":J"+kind,kind,pre(l,q),scale_dirs(c,t=.06))); msg.append((kind,round(pr,5),lam,round(float(c.pow(2).mean().sqrt()),3)))
        if l%4==3 or l==22: P("layer",l,msg)
    del xs,A,ga; torch.cuda.empty_cache() if ws.dev.type=="cuda" else None
    for l in range(16): k=pre(l,"mlp.gate_proj"); dirs.append((2,l,"gate:scalar","svh",k,torch.full((ws.get_scales(k)[1].numel(),),.08)))
    for l in (7,19,11,15): k=pre(l,"self_attn.o_proj"); dirs.append((1,l,"o:scalar","svh",k,torch.full((n,),-.08)))
    P("dirs",len(dirs))
    def cur(kind,t): return ws.get_scales(t)[{"suh":0,"svh":1}[kind]].clone()
    def put(kind,t,base,v): ws.set_scales(t,**{kind:base*v.exp()})
    fold=(torch.arange(B.R,device=B.dev) if small else B.rd)%3; dirs.sort(key=lambda d:(d[0],-d[1])); done=[];gr=[];AA=[]
    for a,d in enumerate(dirs):
        if small and a%4: continue
        if not small and time.time()-T0>FD_DEADLINE: P("deadline at",a,"of",len(dirs)); break
        _,l,nm,kind,t,v=d; base=cur(kind,t); put(kind,t,base,v); h1=B.norm(B.run(l,C))[0]; put(kind,t,base,v*0); dh=h1-h0
        gg=(g*dh).sum(1); gr.append(torch.stack([gg[fold==f].sum() for f in range(3)])/B.R)
        dz=torch.cat([torch.bmm(W[S[c:c+4096]].float(),dh[c:c+4096,:,None])[...,0] for c in range(0,B.R,4096)]); dz=dz-(Q*dz).sum(1,keepdim=True)
        AA.append((sq*dz).half()); done.append(d)
    P("dirs measured",len(done)); X=torch.stack(AA); Hf=[]
    for f in range(3):
        x=X[:,fold==f].reshape(len(done),-1); K=0
        for c in range(0,x.shape[1],200000): y=x[:,c:c+200000].float(); K=K+y@y.T
        Hf.append((K/B.R).double().cpu())
    Gf=[torch.stack(gr)[:,f].double().cpu() for f in range(3)]; c,lam,tab,pr=cvsolve(Hf,Gf,[.03,.1,.3,1,3,10]); P("CV",tab,"lam",lam,"in-sample pred",round(pr,5))
    tot=sum(Gf); hh=sum(Hf).diagonal()
    for fam in sorted({d[2] for d in done}):
        ii=[i for i,d in enumerate(done) if d[2]==fam]; print(fam,"solo gain %.5f"%float((tot[ii]**2/hh[ii]/2).sum()),"c:",{done[i][1]:round(float(c[i]),2) for i in ii})
    del X,AA,C; bases={(d[3],d[4]):cur(d[3],d[4]) for d in done}
    def app(al):
        ac={}
        for i,d in enumerate(done): ac[(d[3],d[4])]=ac.get((d[3],d[4]),0)+al*float(c[i])*d[5]
        for k,v in ac.items(): put(k[0],k[1],bases[k],v.clamp(-.6,.6))
    res=[]
    for al in (1.0,.7): app(al); p1,k1=E.kl(E.run()); res.append((k1,al)); P("GN alpha",al,"held-out vs parent",cmp(e0,p1,k0,k1))
    best=min(res+[(k0,0.)]); app(best[1]); P("applied",best)
