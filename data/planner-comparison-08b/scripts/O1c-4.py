import math, time
import numpy as np, torch, torch.nn.functional as F
from ktqar.wsp import batch as B_
from ktqar.wsp.batch import groups, kwargs, BF
from ktqar.wsp.levelio import FINAL_NORM

T0 = time.time()
def say(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

class Set:
    """a document set as fixed padded batches; row order = batch order; `st[l]` = the student's input of layer l"""
    def __init__(s, ws, docs, maxtok, gold=True):
        s.ws, s.m = ws, ws.model; m = s.m; g = ws.gold; dev = s.dev = m.devs[-1]
        if dev.type == "cpu": docs = list(docs)[:3]; maxtok = 128
        s.docs = list(docs); ids = [g.ids(i, 0, min(g.ntok(i), maxtok)) for i in s.docs]
        hs = [m.embed(t)[0] for t in ids]; s.gr = groups([len(h) for h in hs]); s.ix = []; s.x0 = []; s.kw = []
        rd, rj, sc, T = [], [], [], []; off = 0
        for ix in s.gr:
            x = B_.pad(hs, ix, dev); L = x.shape[1]; s.x0.append(x); s.kw.append(None)
            s.ix.append(torch.cat([torch.arange(len(hs[i])) + b * L for b, i in enumerate(ix)]).to(dev))
            for i in ix:
                n = len(hs[i]); rd.append(np.full(n, i)); rj.append(np.arange(n))
                j, r = g.scored(s.docs[i], 0, n); j = np.asarray(j)
                if len(j): sc.append(j + off); T.append(g.targets(r, "cpu"))
                off += n
        s.row_doc = torch.from_numpy(np.concatenate(rd)).to(dev); s.row_pos = torch.from_numpy(np.concatenate(rj)).to(dev)
        s.sc = torch.from_numpy(np.concatenate(sc)).to(dev); s.N = len(s.sc); s.sdoc = s.row_doc[s.sc]
        s.tid, s.tlp, s.pt = (torch.cat([t[k] for t in T]).to(dev) for k in range(3))
    def flat(s, xs): return torch.cat([x.reshape(-1, x.shape[-1])[ix] for x, ix in zip(xs, s.ix)])
    def unflat(s, f):
        out, o = [], 0
        for x, ix in zip(s.x0, s.ix):
            y = torch.zeros(x.shape[0] * x.shape[1], f.shape[-1], dtype=BF, device=s.dev); y[ix] = f[o:o + len(ix)].to(BF); o += len(ix); out.append(y.view(x.shape[0], x.shape[1], -1))
        return out
    def layer(s, l, xs, subs=(), ly=None, noin=(), scored=False):
        if scored and not hasattr(s, 'ixs'):
            f = torch.zeros(len(s.row_doc), dtype=torch.bool, device=s.dev); f[s.sc] = True; o = 0; s.ixs = []
            for ix in s.ix: s.ixs.append(ix[f[o:o + len(ix)]]); o += len(ix)
        ly = ly or s.m.layers[l]; cur = {}; rec = {k: ([], []) for k in subs}; out = []
        hd = [ly.get_submodule(k).register_forward_hook(lambda mod, i, o, k=k: cur.__setitem__(k, (i[0], o))) for k in subs]
        try:
            for x, ix in zip(xs, s.ixs if scored else s.ix):
                out.append(ly(x, **kwargs(s.m, x, s.dev)).to(BF))
                for k in subs:
                    for q in (0, 1): t = cur[k][q]; rec[k][q].append(t.reshape(-1, t.shape[-1])[ix].to(BF) if q or k not in noin else t.new_zeros(1, 1))
        finally:
            for h in hd: h.remove()
        return (out, {k: (torch.cat(a), torch.cat(b)) for k, (a, b) in rec.items()}) if subs else out
    def states(s, lo=0):
        s.st = [s.x0]
        for l in range(s.m.NL):
            s.st.append(s.layer(l, s.st[-1]))
            if l < lo: s.st[l] = None
        s.h = s.final(s.st[-1]); return s
    def run(s, l, xs):
        for j in range(l, s.m.NL): xs = s.layer(j, xs)
        return s.final(xs)
    def final(s, xs): return s.flat([s.m.fnorm(x) for x in xs])
    def head(s, S=0, h=None, grad=True, chunk=512, seed=0):
        """per scored row: KL, r = (q - p) W (the head's residual in hidden space) and S sampled centred token rows E (E E^T = the head's Fisher)"""
        W = s.m.head; Wf = W.float(); h = (s.h if h is None else h)[s.sc]; K, G, E = [], [], []; gen = torch.Generator(device=s.dev); gen.manual_seed(seed)
        for c in range(0, s.N, chunk):
            z = F.linear(h[c:c + chunk], W).float(); tid, tlp, pt = s.tid[c:c + chunk], s.tlp[c:c + chunk], s.pt[c:c + chunk].clamp_min(0)
            q = torch.softmax(z, -1); lq = torch.log_softmax(z, -1).gather(1, tid); p = tlp.exp(); qt = q.gather(1, tid)
            tail = (q.scatter(1, tid, 0.0)).sum(1).clamp_min(1e-12)
            K.append((p * (tlp - lq)).sum(1) + torch.where(pt > 0, pt * (pt.clamp_min(1e-30).log() - tail.log()), torch.zeros_like(pt)))
            if not grad: continue
            r = q * (1 - pt / tail)[:, None]; r.scatter_(1, tid, qt - p); G.append((r @ Wf)); del r
            if S:
                cdf = q.cumsum(-1); u = torch.rand(len(q), S, device=s.dev, generator=gen) * cdf[:, -1:]
                v = torch.searchsorted(cdf.contiguous(), u).clamp_max(q.shape[1] - 1); E.append((Wf[v] - (q @ Wf)[:, None]).to(BF)); del cdf
            del z, q
        s.k = torch.cat(K)
        if grad: s.g = torch.cat(G)
        if S: s.E = torch.cat(E)
        return float(s.k.double().mean())
    def bytype(s, k0, k1):
        out = {}; g = s.ws.gold; dl = []
        for a, i in enumerate(s.docs):
            q = s.sdoc == a
            if q.any():
                x0, x1 = float(k0[q].sum()), float(k1[q].sum()); dl.append(math.log(max(x1, 1e-9) / max(x0, 1e-9))); c = g.docs[i].get("category", "?"); o = out.setdefault(c, [0, 0]); o[0] += x0; o[1] += x1
        dl = np.asarray(dl); return f"KL {float(k0.mean()):.5f} -> {float(k1.mean()):.5f} ratio {float(k1.sum()/k0.sum()):.4f} median doc {math.exp(np.median(dl)):.4f} worse {np.mean(dl>0):.2f} | " + " ".join(f"{c}:{b/a:.3f}" for c, (a, b) in out.items())

def cgs(H, b, lams, it=60):
    """(H + lam I) x = b for every lam at once (conjugate gradient); -> [k, len(lams)]"""
    lam = torch.as_tensor(lams, dtype=H.dtype, device=H.device)[None]; x = torch.zeros(len(b), lam.shape[1], dtype=H.dtype, device=H.device)
    D = 1 / (H.diagonal()[:, None] + lam); r = b[:, None] - 0 * x; z = D * r; p = z.clone(); rz = (r * z).sum(0)
    for _ in range(it):
        Ap = H @ p + lam * p; a = rz / (p * Ap).sum(0).clamp_min(1e-38); x += a * p; r -= a * Ap; z = D * r; rn = (r * z).sum(0); p = z + rn / rz.clamp_min(1e-38) * p; rz = rn
    return x

GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
def fit_gain(x, b, e, half, what="", grid=GRID, clip=0.4):
    """theta = argmin mean[(x*theta).b] + 1/2 mean[((x*theta).e)^2] + lam/2 |theta|^2; lam picked by 2-fold document cross-validation. x [N,k], b [N,k], e(s) -> [N,k]"""
    k = x.shape[1]; H = [torch.zeros(k, k, device=x.device) for _ in (0, 1)]; g = []; n = []
    for f in (0, 1):
        q = (half == f).nonzero()[:, 0]; n.append(max(len(q), 1)); gg = torch.zeros(k, device=x.device)
        for c in range(0, len(q), 8192): gg += (x[q[c:c + 8192]].float() * b(q[c:c + 8192])).sum(0)
        g.append(-gg)
        S = e(None)
        for a in range(S):
            for c in range(0, len(q), 8192): p = x[q[c:c + 8192]].float() * e((a, q[c:c + 8192])); H[f] += p.T @ p / S
    md = float((H[0] + H[1]).diagonal().mean()) / sum(n); lams = [l * md for l in grid]; cv = 0
    for f in (0, 1):
        X = cgs(H[f] / n[f], g[f] / n[f], lams).clamp(-clip, clip); o = 1 - f
        cv = cv + (-(X * (g[o] / n[o])[:, None]).sum(0) + 0.5 * (X * (H[o] / n[o] @ X)).sum(0)) / 2
    i = int(cv.argmin()); Ht = (H[0] + H[1]) / sum(n); gt = (g[0] + g[1]) / sum(n)
    th = cgs(Ht, gt, [lams[i] / 2 if i else lams[i]])[:, 0].clamp(-clip, clip)
    if float(cv[i]) > 0: th = th * 0
    return th, float(cv[i]), f"{what} cv {float(cv[i]):+.5f} fit {float(-(gt@th)+0.5*th@(Ht@th)):+.5f} lam {grid[i]} |th| {float(th.pow(2).mean().sqrt()):.4f}"

def jac(J, l, eps=0.3, block=64, seed=0):
    """mean linear map from a change of the residual after layer l to the change of the final hidden state, by regression on random finite perturbations"""
    m = J.m; a, c = J.flat(J.st[l]).float(), J.flat(J.st[l + 1]).float(); u = c - a; g = torch.Generator(device=J.dev); g.manual_seed(seed + l)
    bid = J.row_doc * 100000 + J.row_pos // block; _, bid = bid.unique(return_inverse=True)
    sg = (torch.randint(0, 2, (int(bid.max()) + 1, u.shape[1]), device=J.dev, generator=g) * 2 - 1).float()
    P = (c + eps * u * sg[bid]).to(BF); d = P.float() - c; dh = J.run(l + 1, J.unflat(P)).float() - J.h.float()
    va = J.row_doc % 5 == 0; tr = ~va; G = d[tr].T @ d[tr]; G += 1e-3 * G.diagonal().mean() * torch.eye(len(G), device=J.dev)
    M = torch.linalg.solve(G.double().cpu(), (d[tr].T @ dh[tr]).double().cpu()).float().to(J.dev)
    r2 = 1 - float((dh[va] - d[va] @ M).pow(2).sum() / dh[va].pow(2).sum()); return M, r2

def mul(ws, key, side, th):
    suh, svh = ws.get_scales(key)
    if side == "svh": ws.set_scales(key, svh=svh * th.exp().cpu())
    else: ws.set_scales(key, suh=suh * th.exp().cpu())

def writer_dirs(ws, A, l, M, classes, S):
    """closed-form gains of layer l's tensors toward the head's residual, through the mean map M"""
    m = A.m; pre = f"{m.L}.{l}."; att = "linear_attn.out_proj" if m.layer_types[l] == "linear_attention" else "self_attn.o_proj"
    src = "linear_attn.in_proj_z" if m.layer_types[l] == "linear_attention" else "self_attn.q_proj"
    _, tp = A.layer(l, A.st[l], (att, src, "mlp.gate_proj", "mlp.down_proj")); half = A.sdoc % 2; th, logs = {}, []; E = A.E; eps = 0.1
    gM = A.g @ M.T; EM = torch.stack([E[:, a].float() @ M.T for a in range(S)], 1).to(BF)
    for w, gate, nm in ((att, src, "out"), ("mlp.down_proj", "mlp.gate_proj", "down")):
        key = pre + w; x, y = (t[A.sc] for t in tp[w])
        if nm + ".svh" in classes:
            t, cv, s = fit_gain(y, lambda q: gM[q], lambda a: S if a is None else EM[a[1], a[0]].float(), half, f"{l}.{nm}.svh"); th[nm + ".svh"] = (key, "svh", t); logs.append(s)
        V = ws.effective_weight(key, with_suh=True)
        bf = lambda q: gM[q] @ V.T
        ef = lambda a: min(S, 2) if a is None else EM[a[1], a[0]].float() @ V.T
        if nm + ".suh" in classes:
            t, cv, s = fit_gain(x, bf, ef, half, f"{l}.{nm}.suh"); th[nm + ".suh"] = (key, "suh", t); logs.append(s)
        if nm + ".gate" in classes:
            z = tp[gate][1][A.sc].float(); n = None
            if gate.endswith("q_proj"): n = z.shape[1]; z = z.view(len(z), -1, 512)[..., 256:].reshape(len(z), -1)
            r = torch.sigmoid(z * (1 + eps)) / torch.sigmoid(z).clamp_min(1e-20)
            if n is None: r = r * (1 + eps)
            t, cv, s = fit_gain((x.float() * (r - 1) / eps).to(BF), bf, ef, half, f"{l}.{nm}.gate")
            if n is not None: f = torch.zeros(n, device=t.device); f.view(-1, 512)[:, 256:] = t.view(-1, 256); t = f
            th[nm + ".gate"] = (pre + gate, "svh", t); logs.append(s)
    return th, logs

def gn(B, D, ridge=0.02, lo=-0.5, hi=1.5):
    """strengths of the measured directions: D [(name, dh rows)] -> least squares in the head's Fisher metric, 2-fold doc cross-validated prediction printed"""
    n = len(D); half = B.sdoc % 2; S = B.E.shape[1]; g = torch.zeros(2, n, dtype=torch.float64); H = torch.zeros(2, n, n, dtype=torch.float64)
    P = torch.empty(n, B.N, S, device=B.dev)
    for i, (_, d) in enumerate(D):
        d = d.float(); gi = (d * B.g).sum(1)
        for f in (0, 1): g[f, i] = float(gi[half == f].double().sum())
        for a in range(S): P[i, :, a] = (d * B.E[:, a].float()).sum(1)
    for f in (0, 1): p = P[:, half == f].reshape(n, -1); H[f] = (p @ p.T).double().cpu() / S
    cnt = [int((half == f).sum()) for f in (0, 1)]
    def solve(H, g):
        dg = H.diagonal().clone().clamp_min(1e-12); R = H + ridge * torch.diag(dg); a = torch.zeros(n, dtype=torch.float64)
        for _ in range(300):
            for i in range(n): a[i] = float(((-g[i] - R[i] @ a + R[i, i] * a[i]) / R[i, i]).clamp(lo, hi))
        return a
    f = lambda a, H, g: float(g @ a + 0.5 * a @ H @ a); cv = []
    for k in (0, 1): a = solve(H[k] / cnt[k], g[k] / cnt[k]); cv.append(f(a, H[1 - k] / cnt[1 - k], g[1 - k] / cnt[1 - k]))
    Ht, gt = (H[0] + H[1]) / sum(cnt), (g[0] + g[1]) / sum(cnt); a = solve(Ht, gt)
    return a, gt, Ht.diagonal(), sum(cv) / 2, f(a, Ht, gt)

def jac2(J, l, prior, eps=0.3, block=64, seed=0):
    """as jac, with the map after layer l + 1 as the prior and the ridge picked on held-out documents; + the isotropic curvature the mean map does not explain"""
    m = J.m; a, c = J.flat(J.st[l]).float(), J.flat(J.st[l + 1]).float(); u = c - a; g = torch.Generator(device=J.dev); g.manual_seed(seed + l)
    bid = J.row_doc * 100000 + J.row_pos // block; _, bid = bid.unique(return_inverse=True)
    sg = (torch.randint(0, 2, (int(bid.max()) + 1, u.shape[1]), device=J.dev, generator=g) * 2 - 1).float()
    P = (c + eps * u * sg[bid]).to(BF); d = P.float() - c; dh = J.run(l + 1, J.unflat(P)).float() - J.h.float()
    va = J.row_doc % 5 == 0; tr = ~va; M0 = torch.zeros(1024, 1024, device=J.dev) if prior is None else prior
    R = dh - d @ M0; w, Q = torch.linalg.eigh((d[tr].T @ d[tr]).double().cpu()); w, Q = w.float().to(J.dev).clamp_min(0), Q.float().to(J.dev); T = Q.T @ (d[tr].T @ R[tr]); den = float(dh[va].pow(2).sum()); best = None
    for r in (1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3, 10, 100):
        M = M0 + Q @ (T / (w + r * w.mean())[:, None]); e = float((dh[va] - d[va] @ M).pow(2).sum()) / den
        if best is None or e < best[0]: best = (e, r, M)
    e, r, M = best; ds, hs = d[J.sc], dh[J.sc]; S = J.E.shape[1]; tot = ex = 0.0
    for a_ in range(S): Ea = J.E[:, a_].float(); tot += float((hs * Ea).sum(1).pow(2).mean()) / S; ex += float(((ds @ M) * Ea).sum(1).pow(2).mean()) / S
    c_l = max(tot - ex, 0.0) / float(ds.pow(2).sum(1).mean()); return M, 1 - e, r, c_l, ex / tot

def absorb(A, dh):
    """the head's residual after a fitted change dh of the final hidden state (the same quadratic model every fit uses)"""
    S = A.E.shape[1]
    for a in range(S): Ea = A.E[:, a].float(); A.g += Ea * ((dh * Ea).sum(1, keepdim=True) / S)

def writer_dirs2(ws, A, l, M, c_l, classes, gen):
    """writer_dirs, one tensor after the other: each fit sees the head's residual left by the ones before it"""
    m = A.m; pre = f"{m.L}.{l}."; lin = m.layer_types[l] == "linear_attention"; att, src = ("linear_attn.out_proj", "linear_attn.in_proj_z") if lin else ("self_attn.o_proj", "self_attn.q_proj")
    half = A.sdoc % 2; th, logs = {}, []; eps = 0.1; S = A.E.shape[1]
    EM = torch.stack([A.E[:, a].float() @ M.T + math.sqrt(c_l) * torch.randn(A.N, 1024, device=A.dev, generator=gen) for a in range(S)], 1).to(BF)
    for w, gate, nm in (("mlp.down_proj", "mlp.gate_proj", "down"), (att, src, "out")):
        tp = None; _, tp = A.layer(l, A.st[l], (w, gate), noin=(gate,), scored=True); key = pre + w; V = ws.effective_weight(key, with_suh=True)
        for c in classes:
            if not c.startswith(nm + "."): continue
            gM = A.g @ M.T; x = tp[w][0]; n = None
            if c.endswith("svh"): t, cv, s = fit_gain(tp[w][1], lambda q: gM[q], lambda a: S if a is None else EM[a[1], a[0]].float(), half, c); d = tp[w][1].float() * t; rec = (key, "svh", t)
            else:
                if c.endswith("gate"):
                    zz = tp[gate][1]; n = zz.shape[1] if gate.endswith("q_proj") else None; x1 = torch.empty_like(x)
                    for q in range(0, len(x), 8192):
                        z = zz[q:q + 8192].float()
                        if n is not None: z = z.view(len(z), -1, 512)[..., 256:].reshape(len(z), -1)
                        r = torch.sigmoid(z * (1 + eps)) / torch.sigmoid(z).clamp_min(1e-20) * (1 + eps if n is None else 1); x1[q:q + 8192] = (x[q:q + 8192].float() * (r - 1) / eps).to(BF)
                    x = x1
                t, cv, s = fit_gain(x, lambda q: gM[q] @ V.T, lambda a: min(S, 2) if a is None else EM[a[1], a[0]].float() @ V.T, half, c)
                d = torch.cat([(x[q:q + 8192].float() * t) @ V for q in range(0, len(x), 8192)]); rec = (key, "suh", t)
                if c.endswith("gate"):
                    if n is not None: f = torch.zeros(n, device=t.device); f.view(-1, 512)[:, 256:] = t.view(-1, 256); t = f
                    rec = (pre + gate, "svh", t)
            th[c] = rec; logs.append(s); absorb(A, d @ M)
    return th, logs

def o3_dirs(ws, J):
    """log moment ratios (teacher / student on the same tokens) of every linear's svh, the input norms and the decay shift, on the J documents"""
    from ktqar.wsp import fwsp
    m = ws.model; ht = J.x0; TH = {}; rms = lambda t: t.float().pow(2).mean(0).sqrt().clamp_min(1e-9); ra = lambda a, b: (rms(a) / rms(b)).clamp(0.7, 1.4).log()
    for l in range(m.NL):
        lin = m.layer_types[l] == "linear_attention"; pre = f"{m.L}.{l}."
        fam = {"qkv.o3": ["linear_attn.in_proj_qkv"], "z.o3": ["linear_attn.in_proj_z"], "out.o3": ["linear_attn.out_proj"]} if lin else {"qkv.o3": ["self_attn.k_proj", "self_attn.v_proj"], "z.o3": ["self_attn.q_proj"], "out.o3": ["self_attn.o_proj"]}
        fam.update({"gate.o3": ["mlp.gate_proj"], "up.o3": ["mlp.up_proj"], "down.o3": ["mlp.down_proj"]}); subs = [s for v in fam.values() for s in v] + (["linear_attn.in_proj_a"] if lin else [])
        tl = fwsp.teacher_layer(ws, l); ht, tt = J.layer(l, ht, subs, ly=tl); _, ts = J.layer(l, J.st[l], subs)
        for c, v in fam.items(): TH[(l, c)] = ("many", [(pre + s, "svh", ra(tt[s][1], ts[s][1])) for s in v])
        if lin: nm = f"{m.LP}layers.{l}.linear_attn.dt_bias"; s = "linear_attn.in_proj_a"; TH[(l, "dt")] = ("dt", nm, fwsp._dt_shift(ts[s][1].float(), tt[s][1].float(), ws.get_param(nm).to(J.dev)))
        s = fam["qkv.o3"][0]; TH[(l, "innorm.o3")] = ("norm", f"{m.LP}layers.{l}.input_layernorm.weight", ra(tt[s][0], ts[s][0]))
        del tl
    return TH

def put(ws, d, a):
    if d[0] == "norm": ws.scale_norm(d[1], (a * d[2]).exp().cpu())
    elif d[0] == "dt": ws.set_param(d[1], ws.get_param(d[1]) + a * d[2].cpu())
    elif d[0] == "many": [mul(ws, k, s, a * t) for k, s, t in d[1]]
    else: mul(ws, d[0], d[1], a * d[2])
def snap(ws, d):
    if d[0] == "norm": g = ws.get_norm_gain(d[1]); return lambda: ws.set_norm_gain(d[1], g)
    if d[0] == "dt": g = ws.get_param(d[1]); return lambda: ws.set_param(d[1], g)
    ks = [i[0] for i in d[1]] if d[0] == "many" else [d[0]]; sv = [(k, [t.clone() for t in ws.get_scales(k)]) for k in ks]
    return lambda: [ws.set_scales(k, suh=a, svh=b) for k, (a, b) in sv]
DB, NB, STEP, DJ = [i for i in range(400) if i % 10 == 6], 768, 0.5, [i for i in range(400) if i % 10 == 8]
def free():
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def strengths(ws, TH, spec, tag, tmax, extra=()):
    """measure every group direction by a real forward pass, solve the strengths jointly on the B documents, apply"""
    B = Set(ws, DB, NB).states(); k = B.head(12, seed=1); sync(); say(tag, "B set", len(B.row_doc), "tokens", B.N, "scored, KL", k); G, D = [], []
    for nm, items in list(extra) + [(f"{c}[{a}-{b-1}]", [(l, c) for l in range(a, b) if (l, c) in TH]) for c, gs in spec for a, b in gs]:
        if time.time() - T0 > tmax: say("time guard at", nm); break
        if not items: continue
        un = [snap(ws, TH[i]) for i in items]; [put(ws, TH[i], STEP) for i in items]; l0 = min(i[0] for i in items); h = B.run(l0, B.st[l0]) if l0 < 24 else B.final(B.st[-1]); [f() for f in un]
        d = ((h.float() - B.h.float())[B.sc] / STEP).to(BF)
        if float(d.abs().max()) > 0: G.append((nm, items)); D.append((nm, d))
    a, g, Hd, cv, fit = gn(B, D); sync(); say(f"{tag} strengths: predicted {fit:+.5f}, cross-validated {cv:+.5f} nats")
    print("   " + "; ".join(f"{nm} {float(x):+.2f} ({float(-gi*gi/hi/2):+.4f}@{float(-gi/hi):+.2f})" for (nm, _), x, gi, hi in zip(G, a, g, Hd)))
    if cv >= 0: say('not applied: no cross-validated gain'); return
    for (nm, items), x in zip(G, a): [put(ws, TH[i], float(x)) for i in items]
    k0 = B.k.clone(); B.head(h=B.run(0, B.x0), grad=False); say(tag, "B", B.bytype(k0, B.k))

off = lambda *o: [i for i in range(400) if i % 10 in o]
DV, DC, DF = off(7), off(3), off(0, 1, 2, 4, 5, 6, 8, 9)
S, NROWS, NF = 3, 32768, 2560

def table_x0(s, T):
    out = []
    for ix in s.gr: out.append(B_.pad([T[t] for t in s.idl], ix, s.dev) if len(s.gr) == 1 else B_.pad({i: T[s.idl[i]] for i in ix}, ix, s.dev))
    return out

def with_ids(s):
    g = s.ws.gold; o = [int((s.row_doc == i).sum()) for i in range(len(s.docs))]
    s.idl = [torch.as_tensor(g.ids(d, 0, n), dtype=torch.long, device=s.dev) for d, n in zip(s.docs, o)]; return s

def edit(ws):
    m = ws.model; dev = m.devs[-1]; cpu = dev.type == "cpu"; W0 = m.head; free = (lambda: None) if cpu else torch.cuda.empty_cache
    C0 = Set(ws, DC, 1024); C0.head(h=C0.run(0, C0.x0), grad=False); c0 = C0.k; del C0
    J = Set(ws, DJ, 768).states(); TH = o3_dirs(ws, J); del J; free(); sync(); say("o3 directions"); L1 = [(l, l + 1) for l in (range(23, -1, -1) if not cpu else (23, 12))]
    strengths(ws, TH, [("qkv.o3", L1), ("out.o3", L1), ("z.o3", [(a, a + 4) for a in range(0, 24, 4)])], "O3 per layer", 95); del TH; free()
    V, C = with_ids(Set(ws, DV, 1024)), with_ids(Set(ws, DC, 1024)); base = {}
    def ev(s, T, x0=True):
        m.head = T; s.head(h=s.run(0, table_x0(s, T)) if x0 else s.h0, grad=False); m.head = W0; return s.k
    for s in (V, C): s.h0 = s.run(0, s.x0); s.head(h=s.h0, grad=False); s.k0 = s.k.clone()
    say("V", V.N, float(V.k0.mean()), "C", C.N, float(C.k0.mean())); say("C after O3 per layer", C.bytype(c0, C.k0))
    F_ = with_ids(Set(ws, DF, NF)); X = F_.flat(F_.x0).float(); Cx = X.T @ X / len(X); ex = float(Cx.diagonal().sum()); cnt = torch.bincount(torch.cat(F_.idl), minlength=len(W0)).double(); del X
    h = F_.run(0, F_.x0); F_.x0 = None; free(); sync(); say("F forward", len(F_.row_doc)); k = F_.head(S, h=h, seed=11); H, g, E = h[F_.sc], F_.g, F_.E; N = F_.N; sync(); say("F head", N, "KL", k); del h
    # importance of a token: the teacher's probability mass + its use as an input
    imp = torch.zeros(len(W0), dtype=torch.float64, device=dev); imp.index_add_(0, F_.tid.flatten(), F_.tlp.exp().flatten().double()); imp += cnt; F_.tid = F_.tlp = None; free()
    CH = 8192; G0 = torch.zeros(1024, 1024, device=dev); Ch, Ce = G0.clone(), G0.clone()
    for c in range(0, N, CH):
        hh = H[c:c + CH].float(); G0 += hh.T @ g[c:c + CH] / N; Ch += hh.T @ hh / N
        for a in range(S): e = E[c:c + CH, a].float(); Ce += e.T @ e / (N * S)
    del F_.g; g = None; free()
    lh, U = torch.linalg.eigh(Ch.double().cpu()); le, Q = torch.linalg.eigh(Ce.double().cpu()); lh, U, le, Q = (t.float().to(dev) for t in (lh.clamp_min(0), U, le.clamp_min(0), Q)); md = float(lh.mean() * le.mean())
    def hvp(A, lam, gam):
        R = lam * A + gam * A @ Cx
        for c in range(0, N, CH):
            hh = H[c:c + CH].float(); d = hh @ A; t = torch.zeros_like(d)
            for a in range(S): e = E[c:c + CH, a].float(); t += e * (d * e).sum(1, keepdim=True)
            R += hh.T @ t / (N * S)
        return R
    def solve(A, lam, gam, it):
        P = 1 / (lh[:, None] * le[None] + lam + gam * float(Cx.diagonal().mean())); pre = lambda R: U @ ((U.T @ R @ Q) * P) @ Q.T
        r = -G0 - hvp(A, lam, gam); z = pre(r); p = z.clone(); rz = (r * z).sum()
        for _ in range(it): Ap = hvp(p, lam, gam); a = rz / (p * Ap).sum(); A = A + a * p; r = r - a * Ap; z = pre(r); rn = (r * z).sum(); p = z + rn / rz * p; rz = rn
        return A, float(r.norm() / G0.norm())
    tab = lambda A: (W0.float() + W0.float() @ A.T).to(BF)
    A = torch.zeros(1024, 1024, device=dev); gam0 = 1.2 / ex; best = None; IT = 12 if not cpu else 2
    def trial(A, rl, gs, res):
        nonlocal best
        T = tab(A); a = float(ev(V, T, False).mean()); b = float(ev(V, T).mean()); sync(); r = b / float(V.k0.mean())
        say(f"lam {rl} gam {gs} resid {res:.3f} pred {float((G0*A).sum() + 0.5*(A*hvp(A, 0, 0)).sum()):+.5f} input change {float(((A @ Cx) * A).sum())/ex:.5f} |A| {float(A.norm()):.3f} | V head only {a/float(V.k0.mean()):.4f} with input {r:.4f}")
        if best is None or r < best[0]: best = (r, rl, gs, A.clone())
    for rl in (14, 7, 3.5):
        A, res = solve(A, rl * md, gam0, IT); trial(A, rl, 1, res)
        if best[1] != rl or time.time() - T0 > 195: break
    r, rl, gs, A = best; say("picked", rl, gs); T = tab(A); order = torch.argsort(imp - 1e-9 * torch.arange(len(W0), device=dev), descending=True)
    ix = order[:NROWS].sort()[0]; T1 = W0.clone(); T1[ix] = T[ix]; say(NROWS, "rows: V", round(float(ev(V, T1).mean() / V.k0.mean()), 4)); ev(C, T1)
    say("C (held out) table step", C.bytype(C.k0, C.k)); say("C (held out) whole script", C.bytype(c0, C.k)); ws.set_embedding_rows(ix.cpu(), T1[ix].float().cpu())
