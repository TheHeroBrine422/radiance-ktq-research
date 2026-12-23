import time, math, numpy as np, torch
from ktqar.wsp import fwsp, ops, kl as klmod
EPS=1e-12
T0=time.time()
def say(*a): print(f"[{time.time()-T0:.0f}s]",*a,flush=True)
def snap(ws): return ({k:v.clone() for k,v in ws.level.scales.items()},{n:ws.level.get_norm(n) for n in ws.norm_names()+ws.param_names()})
def rest(ws,s,s2=None,a=1.0):
    """s*(s2/s)^a for scales, linear for norms"""
    for k in ws.keys:
        r=[]
        for q in ("suh","svh"):
            v=s[0][f"{k}.{q}"].float()
            if s2 is not None:
                w=s2[0][f"{k}.{q}"].float(); v=torch.where((v!=0)&(w/v>0),v*(w/v).clamp_min(1e-6)**a,v)
            r.append(v)
        ws.set_scales(k,suh=r[0],svh=r[1])
    for n in s[1]:
        v=s[1][n]
        if s2 is not None: v=v+a*(s2[1][n]-v)
        if not torch.equal(ws.level.get_norm(n),v): ws.set_param(n,v)
BASE={}
def ev(ws,name,docs,mt=1024):
    r=ws.kl(docs,mt); p=r["per_doc"]; k=np.array(p["kl_sum"]); n=np.array(p["rows"])
    if "b" not in BASE: BASE["b"]=k
    ra=k/BASE["b"]; g=ws.gold.docs
    cat={}
    for d,a,b in zip(p["doc"],k,BASE["b"]):
        c=g[d].get("category") if isinstance(g[d],dict) else "?"
        x=cat.setdefault(c,[0,0]); x[0]+=a; x[1]+=b
    say(f"{name}: KL {r['kl']:.5f} ratio {k.sum()/BASE['b'].sum():.4f} gm {np.exp(np.log(ra).mean()):.4f} worse {(ra>1).mean():.2f} | "+" ".join(f"{c}:{a/b:.3f}" for c,(a,b) in sorted(cat.items())))
    return k.sum()/BASE['b'].sum()
def walk(ws,docs,mt=1500,suh=True,svh=1.0,target="teacher_out",lam=0.03,dt=1.0,families=None,layers=None,clip=(0.6,1.6),ls_svh=0.0):
    """per group: ridge suh toward target, then svh = LSgain^(ls) * moment^(1-ls) to teacher rms, on the analytically updated output"""
    m=ws.model
    def fn(l,gi,taps,prop):
        eds=[]
        for key in fwsp._keys_in(m,l,families,fwsp.GROUPS[gi]):
            tp=taps[key]; ys=tp.ys; y=tp.target(target); ratio=None
            if suh:
                su=ws.get_scales(key)[0].to(ws.dev); V=ws.effective_weight(key,with_suh=False); xs=tp.xs; idx=torch.arange(len(xs),device=ws.dev)
                s=fwsp.solve_in_diag(xs,[V],[(idx,1.0,[y])],su,lam); ratio=(s/su).clamp(*clip); ratio=torch.nan_to_num(ratio,1.0)
                ys=ys+(xs*(su*(ratio-1)))@V
            c=None
            if svh:
                c=(tp.yt.pow(2).mean(0).sqrt()/ys.pow(2).mean(0).sqrt().clamp_min(EPS))
                if ls_svh: c=c**(1-ls_svh)*((ys*y).sum(0)/ys.pow(2).sum(0).clamp_min(EPS)).clamp_min(0.1)**ls_svh
                c=c.clamp(*clip)**svh
            def e(key=key,ratio=ratio,c=c):
                a,b=ws.get_scales(key)
                ws.set_scales(key,suh=a*ratio.cpu() if ratio is not None else None,svh=b*c.cpu() if c is not None else None)
                return (key,float((ratio-1).abs().mean()) if ratio is not None else 0.,float((c-1).abs().mean()) if c is not None else 0.)
            eds.append(e)
        ka=f"{m.L}.{l}.linear_attn.in_proj_a"
        if dt and gi==0 and ka in taps:
            n=f"{m.LP}layers.{l}.linear_attn.dt_bias"; b=ws.get_param(n).to(ws.dev); d=fwsp._dt_shift(taps[ka].ys,taps[ka].yt,b)*dt
            def e(n=n,d=d): ws.set_param(n,ws.get_param(n)+d.cpu()); return None
            eds.append(e)
        return eds
    lg=fwsp._walk(ws,layers,list(docs),mt,True,True,fn)
    say("walk drift",[round(x,3) for x in lg["drift"][::4]+lg["drift"][-1:]],"mean |suh-1| %.3f |svh-1| %.3f"%tuple(np.mean([e[1:] for e in lg["edits"]],0)))
    return lg
@torch.no_grad()
def fnorm_gn(ws,docs,mt=1500,lam=0.02,rows=16000):
    """one Gauss-Newton solve of KL over the final norm's per-channel gain; returns multiplier"""
    m=ws.model; g=ws.gold; dev=m.devs[-1]; E=None
    N=1024; H=None; n=0; hs=[];T=[]
    for i in docs:
        L=min(g.ntok(i),mt); h,_=m.run(g.ids(i,0,L),0,None,ckpt=False); j,r=g.scored(i,0,L)
        if not len(j): continue
        hs.append(h[torch.from_numpy(j).to(h.device)].float()); T.append(g.targets(r,dev))
    h=torch.cat(hs); tid=torch.cat([t[0] for t in T]); tlp=torch.cat([t[1] for t in T])
    if len(h)>rows:
        p=torch.randperm(len(h),generator=torch.Generator().manual_seed(0))[:rows].to(dev); h,tid,tlp=h[p],tid[p],tlp[p]
    E=m.head.float() if isinstance(m.head,torch.Tensor) else m.head.weight.float()
    d=h.shape[1]; H=torch.zeros(d,d,device=dev,dtype=torch.float64); b=torch.zeros(d,device=dev,dtype=torch.float64)
    for c in range(0,len(h),256):
        x=h[c:c+256]; q=torch.softmax(m.logits(x.to(torch.bfloat16)).float(),-1); pt=tlp[c:c+256].exp(); ti=tid[c:c+256]
        qk=q.gather(1,ti); tail=(1-pt.sum(1,keepdim=True)).clamp_min(0); st=(1-qk.sum(1,keepdim=True)).clamp_min(1e-6)
        t=q*(tail/st); t.scatter_(1,ti,pt)
        b+=(x*((t-q)@E)).sum(0).double()
        # Fisher on the 64 most likely tokens + diag remainder ignored
        v,ix=q.topk(64,-1); Ev=E[ix]; mu=q@E
        J=(Ev-mu[:,None])*x[:,None]*v.sqrt()[...,None]; J=J.reshape(-1,d); H+=(J.T@J).double()
    H/=len(h); b/=len(h); la=lam*float(H.diagonal().mean())
    de=torch.linalg.solve(H+la*torch.eye(d,device=dev,dtype=H.dtype),b).float()
    say("fnorm step |d| mean %.4f max %.3f"%(float(de.abs().mean()),float(de.abs().max())))
    return (1+de.clamp(-.4,.4)).cpu()
FN="model.language_model.norm.weight"
def split(ws,stride=8):
    n=ws.n_docs(); E=list(range(3,n,stride)) if n>30 else list(range(n)); return E,[i for i in range(n) if i not in set(E)] if n>30 else E
BF=torch.bfloat16
class B: pass
def make(ws,docs,T,maxtok=8200):
    """padded batches (right padding is harmless: everything is causal)"""
    g=ws.gold; m=ws.model; dev=ws.dev; ds=sorted(docs,key=lambda i:-min(g.ntok(i),T)); out=[]; c=0
    while c<len(ds):
        L=min(g.ntok(ds[c]),T); L=-(-L//64)*64; nb=max(1,maxtok//L); D=ds[c:c+nb]; c+=nb
        b=B(); b.docs=D; b.L=L; ids=np.zeros((len(D),L),np.int64); b.mask=torch.zeros(len(D),L,dtype=torch.bool); pos=[];tid=[];tlp=[];pt=[];dd=[]
        for a,i in enumerate(D):
            n=min(g.ntok(i),L,T); ids[a,:n]=g.ids(i,0,n); b.mask[a,:n]=True; j,r=g.scored(i,0,n)
            if not len(j): continue
            pos.append(torch.from_numpy(j)+a*L); x=g.targets(r,"cpu"); tid.append(x[0]);tlp.append(x[1]);pt.append(x[2]); dd+=[i]*len(j)
        b.pos=torch.cat(pos).to(dev); b.tid=torch.cat(tid).to(dev); b.tlp=torch.cat(tlp).to(dev); b.pt=torch.cat(pt).to(dev); b.dd=np.array(dd); b.ids=ids; b.mask=b.mask.to(dev)
        out.append(b)
    return out
def emb(ws,b,teacher=False):
    from ktquant_vjp.model import Model
    f=(lambda x:Model.embed(ws.model,x)) if teacher else ws.model.embed
    return f(b.ids.reshape(-1))[0].view(len(b.docs),b.L,-1)
def lay(ws,ly,x):
    m=ws.model; c=m.adapter.new_cache(None,0,False)
    return ly(x,**m.adapter.layer_kwargs(m.rotary[ws.dev if ws.dev in m.rotary else m.devs[0]],x,0,c))
def fwd(ws,b,l=0,x=None,keep=None):
    m=ws.model; x=emb(ws,b) if x is None else x
    for i in range(l,m.NL):
        if keep is not None: keep.append(x)
        x=lay(ws,m.layers[i],x)
    return m.fnorm(x).reshape(-1,x.shape[-1])[b.pos]
def klrows(ws,h,b,ch=1024): return torch.cat([klmod.chunk_kl(h[c:c+ch],ws.model.head,b.tid[c:c+ch],b.tlp[c:c+ch],b.pt[c:c+ch],per_row=True) for c in range(0,len(h),ch)])
def bev(ws,name,bs,hs=None):
    K={};N={};cat={}
    for q,b in enumerate(bs):
        k=klrows(ws,fwd(ws,b) if hs is None else hs[q],b).double().cpu().numpy()
        for i in b.docs:
            s=b.dd==i
            if s.any(): K[i]=k[s].sum(); N[i]=s.sum()
    ds=sorted(K); k=np.array([K[i] for i in ds]); n=np.array([N[i] for i in ds]); key="b%d"%id(bs)
    if key not in BASE: BASE[key]=k
    b0=BASE[key]; r=k/b0
    for i,a,c in zip(ds,k,b0):
        x=cat.setdefault(ws.gold.docs[i].get("category"),[0,0]); x[0]+=a; x[1]+=c
    say(f"{name}: KL {k.sum()/n.sum():.5f} ratio {k.sum()/b0.sum():.4f} gm {np.exp(np.log(r).mean()):.4f} worse {(r>1).mean():.2f} | "+" ".join(f"{c[:5]}:{a/d:.3f}" for c,(a,d) in sorted(cat.items())))
    return k.sum()/b0.sum()+np.exp(np.log(r).mean())
def headfac(ws,h,b,S,seed=0,ch=1024):
    """per row: g=(t-q)@E, F = S Monte-Carlo Fisher factors (E_s-mu)/sqrt(S)"""
    m=ws.model; Ew=m.head; gen=torch.Generator(ws.dev).manual_seed(seed); G=[];Fa=[]
    for c in range(0,len(h),ch):
        q=torch.softmax(m.logits(h[c:c+ch]),-1); ti=b.tid[c:c+ch]; p=b.tlp[c:c+ch].exp(); pt=b.pt[c:c+ch,None].clamp_min(0)
        st=(1-q.gather(1,ti).sum(1,keepdim=True)).clamp_min(1e-6); t=q*(pt/st); t.scatter_(1,ti,p)
        mu=(q.to(BF)@Ew).float(); G.append(((t-q).to(BF)@Ew).float())
        if S: Fa.append(((Ew[torch.multinomial(q,S,True,generator=gen)].float()-mu[:,None])/S**.5).to(BF))
    return torch.cat(G),(torch.cat(Fa) if S else None)
def blocks(sub,n):
    if sub.endswith("in_proj_qkv"): return {"q":slice(0,2048),"k":slice(2048,4096),"v":slice(4096,6144)}
    return {"":slice(0,n)}
def stats_pass(ws,bs):
    """moments of student / teacher / local on fit batches -> dirs: list of dict(name,l,kind,key,vec)"""
    m=ws.model; xs=[emb(ws,b) for b in bs]; xt=[emb(ws,b,True) for b in bs]; dirs=[]
    for l in range(m.NL):
        tl=fwsp.teacher_layer(ws,l); pre=f"{m.L}.{l}."; subs=[k[len(pre):] for k in m.qlin if k.startswith(pre)]; gdn=m.layer_types[l]=="linear_attention"
        if gdn: subs.append("linear_attn.in_proj_a")
        S={s:0 for s in subs}; X={s:0 for s in subs}; dtv=[]
        for q,b in enumerate(bs):
            def run(ly,x):
                rec={}; hd=[ly.get_submodule(s).register_forward_hook(lambda mod,i,o,s=s:rec.__setitem__(s,(i[0],o))) for s in subs]
                y=lay(ws,ly,x); [h.remove() for h in hd]; return y,rec
            xs[q],rs=run(m.layers[l],xs[q]); xt[q],rt=run(tl,xt[q]); M=b.mask.reshape(-1)
            for s in subs:
                f=lambda t:t.reshape(-1,t.shape[-1])[M].float()
                a,yt=f(rs[s][1]),f(rt[s][1])
                if s.endswith("in_proj_a"): dtv.append((a,yt)); continue
                xi=f(rs[s][0]); yl=(xi.to(BF)@tl.get_submodule(s).weight.T).float()
                S[s]=S[s]+torch.stack([(a*a).sum(0),(yt*yt).sum(0),(a*yt).sum(0),(a*yl).sum(0)]).double()
                X[s]=X[s]+torch.stack([(xi*xi).sum(0),f(rt[s][0]).pow(2).sum(0)]).double()
        def add(n,key,kind,v,eps): dirs.append(dict(name=f"{l}.{n}",l=l,key=key,kind=kind,vec=v.float().clamp(-.35,.35),eps=eps))
        for s in subs:
            if s.endswith("in_proj_a"):
                n=f"{m.LP}layers.{l}.linear_attn.dt_bias"; dt=ws.get_param(n).to(ws.dev); d=fwsp._dt_shift(torch.cat([a for a,_ in dtv]),torch.cat([b for _,b in dtv]),dt)
                dirs.append(dict(name=f"{l}.dt.o3",l=l,key=n,kind="dt",vec=d.float().clamp(-1,1),eps=1.0)); dirs.append(dict(name=f"{l}.dt.one",l=l,key=n,kind="dt",vec=torch.ones_like(d).float(),eps=.2)); continue
            ss,tt,st,sl=S[s]; key=pre+s; n=len(ss); short=s.split(".")[-1].replace("in_proj_","").replace("_proj","")
            o3=torch.where((ss>1e-9)&(tt>1e-9),.5*(tt.clamp_min(1e-9)/ss.clamp_min(1e-9)).log(),torch.zeros_like(ss)).clamp(-.35,.35); ls=(st/ss.clamp_min(1e-9))-1; lo=((sl/ss.clamp_min(1e-9))-1).clamp(-.35,.35); ls=ls.clamp(-.35,.35); one=torch.ones_like(o3)
            for bn,sc in blocks(s,n).items():
                z=torch.zeros_like(o3); z[sc]=1; nm=short+bn; sel=(lambda v:v*z)
                if s.endswith("q_proj"):
                    g=(torch.arange(n,device=ws.dev)//256)%2
                    add(nm+"Q.o3",key,"svh",o3*(g==0),1.0); add(nm+"G.o3",key,"svh",o3*(g==1),1.0); add(nm+"G.one",key,"svh",one*(g==1),.08); continue
                add(nm+".o3",key,"svh",sel(o3),1.0)
                if bn in("q","k") or short=="k": continue
                add(nm+".one",key,"svh",sel(one),.08)
                if short in("out","o","down","gate","up"): add(nm+".ls",key,"svh",sel(ls-ls.mean()),1.0)
                if short in("out","o","down"): add(nm+".lo",key,"svh",sel(lo-lo.mean()),1.0)
            if short in("out","o","down"):
                xo=torch.where(X[s].min(0).values>1e-9,.5*(X[s][1].clamp_min(1e-9)/X[s][0].clamp_min(1e-9)).log(),torch.zeros_like(X[s][0])); add(short+".xo3",key,"suh",xo,1.0)
        del tl
    return dirs
def put(ws,d,a):
    """live perturbation a*vec (f32); returns undo"""
    m=ws.model
    if d["kind"]=="dt":
        i=d["l"]; p=m.layers[i].linear_attn.dt_bias; old=p.data.clone(); p.data=(old.float()+a*d["vec"].to(p.device)); return lambda:setattr(p,"data",old)
    t=getattr(m.qlin[d["key"]],d["kind"]); old=t.clone(); t.mul_((a*d["vec"].to(t.device)).exp()); return lambda:t.copy_(old)
def fd(ws,bs,dirs,budget,S=8):
    """columns A (Fisher factors x dh) and gradient for each direction until the budget runs out"""
    m=ws.model; st=[]
    for b in bs:
        b.keep=[]; b.h0=fwd(ws,b,keep=b.keep); b.G,b.F=headfac(ws,b.h0,b,S); b.w=1.0
    n=sum(len(b.h0) for b in bs); say("fit rows",n,"dirs",len(dirs)); A=[];g=[];used=[]; t0=time.time()
    for d in dirs:
        if time.time()-t0>budget: break
        u=put(ws,d,d["eps"]); col=[]; gg=0.
        for b in bs:
            dh=(fwd(ws,b,d["l"],b.keep[d["l"]]).float()-b.h0.float())/d["eps"]; gg+=float((b.G*dh).sum())/n
            col.append((b.F.float()@dh[:,:,None]).reshape(-1))
        u(); A.append((torch.cat(col)/n**.5).half() if False else (torch.cat(col)/n**.5)); g.append(gg); used.append(d)
    say("measured",len(used),"of",len(dirs)); A=torch.stack(A); H=(A@A.T).double().cpu(); return used,torch.tensor(g,dtype=torch.float64),H
def solve(g,H,lam):
    D=H.diagonal().clamp_min(1e-12).sqrt(); Hn=H/D[:,None]/D[None]; return torch.linalg.solve(Hn+lam*torch.eye(len(g),dtype=H.dtype),g/D)/D
def apply(ws,dirs,x,a=1.0):
    acc={}
    for d,c in zip(dirs,x.tolist()): k=(d["key"],d["kind"]); acc[k]=acc.get(k,0)+a*c*d["vec"]
    for (k,kind),v in acc.items():
        if kind=="dt": ws.set_param(k,ws.get_param(k)+v.clamp(-1.5,1.5).cpu())
        else:
            s=ws.get_scales(k); e=v.clamp(-.4,.4).exp().cpu(); ws.set_scales(k,**{kind:s[0 if kind=="suh" else 1]*e})
def fngn(ws,bs,S=4):
    """GN system for the final-norm gain on batches (rows accumulated)"""
    H=0;g=0;n=0;hs=[]
    for b in bs:
        h=fwd(ws,b); hs.append(h); G,Fa=headfac(ws,h,b,S,seed=1); hf=h.float(); g=g+(G*hf).sum(0).double(); n+=len(h)
        J=(Fa.float()*hf[:,None]).reshape(-1,h.shape[1]); H=H+(J.T@J).double()
    return (g/n).cpu(),(H/n).cpu(),hs
_ST=torch.linalg.solve_triangular; _C=[None,None]
def fast_tri(A,Bm,upper=False,unitriangular=True,**k):
    """unit lower solve through a block-doubling inverse (batched trsm is slow on this card); the inverse is shared by the two solves"""
    if _C[0] is not A:
        n=A.shape[-1]; X=torch.ones(*A.shape[:-2],n,1,1,dtype=A.dtype,device=A.device); s=1
        while s<n:
            nb=n//(2*s); L21=A.view(*A.shape[:-2],nb,2*s,nb,2*s).diagonal(dim1=-4,dim2=-2).movedim(-1,-3)[...,s:,:s]
            X1,X2=X[...,0::2,:,:],X[...,1::2,:,:]; Y=torch.zeros(*A.shape[:-2],nb,2*s,2*s,dtype=A.dtype,device=A.device)
            Y[...,:s,:s]=X1; Y[...,s:,s:]=X2; Y[...,s:,:s]=-(X2@(L21@X1)); X=Y; s*=2
        _C[0],_C[1]=A,X[...,0,:,:]; return _C[1]@Bm
    r=_C[1]@Bm; _C[0]=_C[1]=None; return r
def pick_tri(ws,b):
    r={}
    for nm,f in (("lib",_ST),("fast",fast_tri),("lib",_ST),("fast",fast_tri)):
        torch.linalg.solve_triangular=f; t=time.time(); h=fwd(ws,b).float(); s=float(h.sum()); r[nm]=(time.time()-t,h)
    say("tri lib %.3f fast %.3f relerr %.2g"%(r["lib"][0],r["fast"][0],float((r["lib"][1]-r["fast"][1]).norm()/r["lib"][1].norm())))
    torch.linalg.solve_triangular=fast_tri if r["fast"][0]<r["lib"][0]*.97 else _ST
PRI=["down.ls","out.ls","o.ls","down.o3","out.o3","o.o3","out.one","o.one","down.one","gate.one","dt.one","z.o3","qkvv.o3","v.o3","z.one","qkvv.one","v.one","gate.o3","up.o3","dt.o3","down.xo3","gate.ls","up.ls","down.lo","out.lo","out.xo3","o.xo3","qG.one","qG.o3"]
def round_(ws,Edocs,Fdocs,Tf,Te,budget,Xdocs,seed=0,lams=(.03,.1,.3,1.),skip=()):
    cpu=ws.dev.type=="cpu"
    if cpu: Tf=Te=64
    Eb=make(ws,Edocs,Te); Fb=make(ws,Fdocs,Tf); say("batches",len(Eb),len(Fb)); ws.model; pick_tri(ws,Fb[0])
    r0=bev(ws,"base",Eb); s0=snap(ws); dirs=stats_pass(ws,Fb); say("stats",len(dirs))
    dirs=[d for d in dirs if d["name"].split(".",1)[1] in PRI and d["name"].split(".",1)[1] not in skip]; dirs.sort(key=lambda d:(PRI.index(d["name"].split(".",1)[1])//3,(d["l"]*7+3)%24))
    if cpu: dirs=dirs[::30]
    used,g,H=fd(ws,Fb,dirs,budget); print("last measured",used[-1]["name"])
    x1=g/H.diagonal().clamp_min(1e-12); gain=.5*g*x1; o=torch.argsort(-gain)[:40]
    say("top single:"," ".join(f"{used[i]['name']}:{x1[i]:+.2f}({gain[i]*1e3:.2f}m)" for i in o))
    for b in Fb: del b.keep,b.G,b.F,b.h0
    fam={}
    best=(r0,None,None)
    for lam in lams:
        x=solve(g,H,lam); apply(ws,used,x); r=bev(ws,f"lam {lam} pred {float(-(g@x)+.5*x@H@x):.4f}",Eb); rest(ws,s0)
        if r<best[0]: best=(r,lam,x)
    if best[1] is not None:
        apply(ws,used,best[2]); say("chosen",best[1])
        for d,c in zip(used,best[2].tolist()): fam.setdefault(d["name"].split(".",1)[1],[]).append(c)
        say("mean coef"," ".join(f"{k}:{np.mean(v):+.2f}/{np.std(v):.2f}" for k,v in fam.items())); bev(ws,"on fit",Fb); BASE.pop("b%d"%id(Fb),None)
    else: say("no lam helps")
    return Eb,best[0]
def fnround(ws,Eb,Xdocs,T,lams=(.1,.4,1.5)):
    Xb=make(ws,Xdocs,64 if ws.dev.type=="cpu" else T); g2,H2,_=fngn(ws,Xb); hE=[fwd(ws,b) for b in Eb]; r0=bev(ws,"before fnorm",Eb,hE); best=(r0,None)
    for lam in lams:
        y=solve(g2,H2,lam).float(); r=bev(ws,f"fnorm lam {lam} pred {float(-(g2@y.double())+.5*y.double()@H2@y.double()):.4f}",Eb,[(h.float()*(1+y.to(ws.dev))).to(BF) for h in hE])
        if r<best[0]: best=(r,y,lam)
    if best[1] is not None: ws.scale_norm(FN,1+best[1]); say("fnorm chosen",best[2])
_put=put
def put(ws,d,a):
    if "parts" not in d: return _put(ws,d,a)
    us=[_put(ws,p,a) for p in d["parts"]]; return lambda:[u() for u in reversed(us)]
_apply=apply
def apply(ws,dirs,x,a=1.0):
    D=[];X=[]
    for d,c in zip(dirs,x.tolist()):
        for p in d.get("parts",[d]): D.append(p); X.append(c)
    _apply(ws,D,torch.tensor(X),a)
FAM=["out.one","o.one","down.one","gate.one","dt.one","z.o3","z.one","qkvv.o3","v.o3","gate.o3","up.o3","dt.o3","down.xo3","out.xo3","o.xo3","gate.ls","up.ls","down.lo","out.lo","qG.one","qG.o3","qkvq.o3","qkvk.o3","qQ.o3","k.o3"]
MERGE={"o.one":"out.one","v.o3":"qkvv.o3","o.xo3":"out.xo3"}
def edit(ws):
    cpu=ws.dev.type=="cpu"; n=ws.n_docs(); E=list(range(3,n,7)); F=[i for i in range(n) if i%7!=3]
    if cpu: E,F=E[:2],F[:2]
    Eb=make(ws,E,64 if cpu else 768); Fb=make(ws,F if cpu else F[1::3][:88],64 if cpu else 320); ws.model
    r0=bev(ws,"base",Eb); s0=snap(ws); dirs=stats_pass(ws,Fb)
    grp={}
    for d in dirs:
        f=d["name"].split(".",1)[1]
        if f in FAM: grp.setdefault((MERGE.get(f,f),d["l"]//6),[]).append(d)
    tied=[dict(name=f"T{k[1]}.{k[0]}",l=min(p["l"] for p in ps),parts=ps,eps=ps[0]["eps"]) for k,ps in grp.items()]; tied.sort(key=lambda d:(-d["l"]//6,FAM.index(d["name"].split(".",1)[1])))
    # measure tied groups first, then the single layers of the groups with the most gain per second
    m=ws.model; S=8; A=[];g=[];used=[]; t0=time.time(); budget=30 if cpu else 235
    for b in Fb: b.keep=[]; b.h0=fwd(ws,b,keep=b.keep); b.G,b.F=headfac(ws,b.h0,b,S)
    N=sum(len(b.h0) for b in Fb); say("rows",N,"tied",len(tied),"single",sum(len(v) for v in grp.values()))
    def meas(d):
        u=put(ws,d,d["eps"]); col=[]; gg=0.
        for b in Fb:
            dh=(fwd(ws,b,d["l"],b.keep[d["l"]]).float()-b.h0.float())/d["eps"]; gg+=float((b.G*dh).sum())/N; col.append((b.F.float()@dh[:,:,None]).reshape(-1))
        u(); a=torch.cat(col)/N**.5; A.append(a); g.append(gg); used.append(d); return .5*gg*gg/max(float((a*a).sum()),1e-12)
    res=[]
    for d in (tied[::9] if cpu else tied):
        if time.time()-t0>budget*.62: break
        res.append((meas(d),d))
    say("tied done",len(res)); print(" ".join(f"{d['name']}:{v*1e3:.2f}m" for v,d in sorted(res,key=lambda t:-t[0])),flush=True)
    q=[(v/len(d["parts"])/(24-p["l"]+1),i,j,p) for i,(v,d) in enumerate(res) if len(d["parts"])>1 for j,p in enumerate(d["parts"][1:])]; q.sort(key=lambda t:-t[0])
    for *_,p in (q[:4] if cpu else q):
        if time.time()-t0>budget: break
        meas(p)
    M=torch.stack(A); H=(M@M.T).double().cpu(); g=torch.tensor(g,dtype=torch.float64); say("measured",len(used)); del M,A
    for b in Fb: del b.keep,b.G,b.F,b.h0
    best=(r0,None,None)
    for lam in (.02,.07,.25,.8):
        x=solve(g,H,lam); apply(ws,used,x); r=bev(ws,f"lam {lam} pred {float(-(g@x)+.5*x@H@x):.4f}",Eb); rest(ws,s0)
        if r<best[0]: best=(r,lam,x)
    if best[1] is not None:
        apply(ws,used,best[2]); say("chosen",best[1]); print(" ".join(f"{d['name']}={c:.2f}" for d,c in zip(used,best[2].tolist())))
