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
    def layer(s, l, xs, subs=(), ly=None):
        ly = ly or s.m.layers[l]; cur = {}; rec = {k: ([], []) for k in subs}; out = []
        hd = [ly.get_submodule(k).register_forward_hook(lambda mod, i, o, k=k: cur.__setitem__(k, (i[0], o))) for k in subs]
        try:
            for x, ix in zip(xs, s.ix):
                out.append(ly(x, **kwargs(s.m, x, s.dev)).to(BF))
                for k in subs:
                    for q in (0, 1): t = cur[k][q]; rec[k][q].append(t.reshape(-1, t.shape[-1])[ix].to(BF))
        finally:
            for h in hd: h.remove()
        return (out, {k: (torch.cat(a), torch.cat(b)) for k, (a, b) in rec.items()}) if subs else out
    def states(s):
        s.st = [s.x0]
        for l in range(s.m.NL): s.st.append(s.layer(l, s.st[-1]))
        s.h = s.final(s.st[-1]); return s
    def run(s, l, xs):
        for j in range(l, s.m.NL): xs = s.layer(j, xs)
        return s.final(xs)
    def final(s, xs): return s.flat([s.m.fnorm(x) for x in xs])
    def head(s, S=0, h=None, grad=True, chunk=1024, seed=0):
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

CLASSES = ("down.svh", "down.suh", "down.gate", "out.svh", "out.suh", "out.gate")
GSIZE = 4
DA, DB, DC, DJ = range(0, 400, 5), range(2, 400, 10), range(3, 400, 10), range(1, 400, 10)
NA, NB, NJ = 768, 768, 512

def edit(ws):
    m = ws.model; cpu = m.devs[-1].type == "cpu"; S = 4
    J = Set(ws, DJ, NJ).states(); sync(); say("J set", len(J.row_doc), "tokens")
    A = Set(ws, DA, NA).states(); sync(); say("A set", len(A.row_doc), "tokens"); k = A.head(S); sync(); say("A head", A.N, "KL", k)
    layers = range(m.NL-1,-1,-1) if not cpu else (3, 22, 23); TH = {}; tj = tw = 0; tot = 0
    I = torch.eye(1024, device=A.dev); half = A.sdoc % 2; hs = A.h[A.sc]
    t, cv, s = fit_gain(hs, lambda q: A.g[q], lambda a: S if a is None else A.E[a[1], a[0]].float(), half, "final norm"); TH[(24, "fnorm")] = t; say(s)
    for l in layers:
        if time.time()-T0 > 260: say('time guard: layers below', l+1, 'skipped'); break
        t0 = time.time(); M, r2 = jac(J, l); sync(); t1 = time.time(); th, logs = writer_dirs(ws, A, l, M, CLASSES, S); sync(); tj += t1 - t0; tw += time.time() - t1
        for c, v in th.items(): TH[(l, c)] = v
        say(f"L{l} R2 {r2:.3f} | " + " | ".join(x.split(".", 1)[1] for x in logs))
    say("jac s", tj, "writers s", tw)
    del J, A
    if not cpu: torch.cuda.empty_cache()
    B = Set(ws, DB, NB).states(); k = B.head(12, seed=1); sync(); say("B set", len(B.row_doc), "tokens", B.N, "scored, KL", k)
    G = [("fnorm", [(24, "fnorm")])] + [(f"{c}[{a}-{a+GSIZE-1}]", [(l, c) for l in range(a, a + GSIZE) if (l, c) in TH]) for c in CLASSES for a in range(0, 24, GSIZE)]
    G = [g for g in G if g[1]]; D = []
    def put(items, a):
        for it in items:
            if it[1] == "fnorm": ws.scale_norm(FINAL_NORM, (a * TH[it]).exp().cpu())
            else: key, side, th = TH[it]; mul(ws, key, side, a * th)
    G0 = G; G = []
    for nm, items in G0:
        if time.time()-T0 > 390: say('time guard at', nm); break
        if all(float((TH[i] if i[1]=='fnorm' else TH[i][2]).abs().max()) == 0 for i in items): continue
        G.append((nm, items))
        sv = [(TH[i][0], ws.get_scales(TH[i][0])) if i[1] != "fnorm" else None for i in items]; f0 = ws.get_norm_gain(FINAL_NORM)
        put(items, 1.0); l0 = min(i[0] for i in items); h = B.run(l0, B.st[l0]) if l0 < 24 else B.final(B.st[-1])
        D.append((nm, (h.float() - B.h.float())[B.sc].to(BF)))
        for q in sv:
            if q: ws.set_scales(q[0], suh=q[1][0], svh=q[1][1])
        ws.set_norm_gain(FINAL_NORM, f0)
    sync(); say("directions measured")
    a, g, Hd, cv, fit = gn(B, D); say(f"GN: predicted {fit:+.5f}, cross-validated {cv:+.5f} nats")
    for (nm, items), x, gi, hi in zip(G, a, g, Hd): print(f"   {nm:18s} alpha {float(x):+.2f}  alone: grad {float(gi):+.5f} curv {float(hi):.5f} best {float(-gi/hi):+.2f}")
    del D
    k0 = B.k.clone()
    C = Set(ws, DC, 1024); xs = C.x0; h0 = C.run(0, xs); C.head(h=h0, grad=False); c0 = C.k.clone()
    for (nm, items), x in zip(G, a): put(items, float(x))
    B.head(h=B.run(0, B.x0), grad=False); say("B", B.bytype(k0, B.k)); C.head(h=C.run(0, xs), grad=False); say("C (held out)", C.bytype(c0, C.k))
