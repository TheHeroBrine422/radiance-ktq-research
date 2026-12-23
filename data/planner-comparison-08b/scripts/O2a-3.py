import math, time
import numpy as np
import torch
from ktqar.wsp import fwsp, ops, batch
BF = torch.bfloat16
T0 = time.time()
def say(*a): print(f"[{time.time()-T0:6.1f}]", *a, flush=True)
def xty(X, Y, c=8192): return sum(X[i:i+c].T @ Y[i:i+c] for i in range(0, len(X), c))
def mm(X, Y, c=8192): return torch.cat([X[i:i+c] @ Y for i in range(0, len(X), c)])

def head_quads(ws, h, r, K, gen):
    """per scored row: G = E^T (q - p) and A [K,H] sampled centred token rows with A^T A ~ E^T (diag q - q q^T) E, and the KL"""
    m = ws.model; g = ws.gold; dev = h.device; E = m.head
    tid, tlp, pt = g.targets(r, dev); Gs, As, kls = [], [], []
    B = 512 if h.is_cuda else 48
    for c in range(0, len(h), B):
        z = m.logits(h[c:c+B].to(BF)); lq = torch.log_softmax(z.float(), -1); q = lq.exp(); t, lp, tail = tid[c:c+B], tlp[c:c+B], pt[c:c+B].clamp_min(0)
        p = lp.exp(); qh = q.gather(1, t); qt = (1 - qh.sum(1)).clamp_min(1e-6)
        d = q * (1 - tail / qt)[:, None]; d.scatter_(1, t, qh - p)
        G = (d.to(BF) @ E).float(); mu = (q.to(BF) @ E).float()
        cdf = q.double().cumsum(1); u = torch.rand(len(q), K, device=dev, generator=gen, dtype=torch.float64) * cdf[:, -1:]
        v = torch.searchsorted(cdf, u).clamp_max(E.shape[0]-1)
        As.append(((E[v].float() - mu[:, None]) / math.sqrt(K)).to(BF)); Gs.append(G)
        kls.append((p * (lp - lq.gather(1, t))).sum(1) + torch.where(tail > 0, tail * (tail.clamp_min(1e-30).log() - qt.log()), torch.zeros_like(tail)))
    return torch.cat(Gs), torch.cat(As), torch.cat(kls)

class KW:
    """fresh layer kwargs per use: the cache object they carry keeps every layer's k / v alive otherwise"""
    def __init__(self, m, xs): self.m, self.d = m, [x[:, :, :1].clone() for x in xs]
    def __getitem__(self, b): return batch.kwargs(self.m, self.d[b], self.d[b].device)
    def __iter__(self): return (self[b] for b in range(len(self.d)))

class Pack:
    """documents as fixed padded batches; rows = real tokens of all batches in order.  states[l] = the student's input of layer l per batch"""
    def __init__(self, ws, docs, T, maxtok=8192):
        self.ws, m, g = ws, ws.model, ws.gold; self.docs = list(docs); self.ids = [g.ids(i, 0, min(g.ntok(i), T)) for i in self.docs]
        self.gr = batch.groups([len(t) for t in self.ids], maxtok); emb = [m.embed(t)[0].to(BF) for t in self.ids]
        self.x0 = [batch.pad(emb, ix, ws.dev) for ix in self.gr]; self.rows = []; self.srow, self.gold, self.sdoc = [], [], []; off = 0; self.rdoc = []
        for ix, x in zip(self.gr, self.x0):
            L = x.shape[1]; rr = []
            for b, i in enumerate(ix):
                n = len(self.ids[i]); rr.append(torch.arange(n) + b * L); j, r = g.scored(self.docs[i], 0, n)
                self.srow.append(torch.from_numpy(np.asarray(j)) + off); self.gold.append(r); self.sdoc.append(torch.full((len(j),), i)); self.rdoc.append(torch.full((n,), i)); off += n
            self.rows.append(torch.cat(rr).to(ws.dev))
        self.N = off; self.srow = torch.cat(self.srow).to(ws.dev); self.sdoc = torch.cat(self.sdoc).to(ws.dev); self.rdoc = torch.cat(self.rdoc).to(ws.dev); self.kw = KW(m, self.x0)
    def flat(self, xs): return torch.cat([x.reshape(-1, x.shape[-1])[r] for x, r in zip(xs, self.rows)])
    def taps(self, l, xs, want):
        """{(sub, 'in' / 'out'): scored rows} of one layer"""
        ly = self.ws.model.layers[l]; rec = {k: [] for k in want}; cur = {}; hd = [ly.get_submodule(s).register_forward_hook(lambda mod, i, o, s=s: cur.__setitem__(s, (i[0], o))) for s in {k[0] for k in want}]; a = 0
        for x, kw, r in zip(xs, self.kw, self.rows):
            ly(x, **kw); q = r[self.srow[(self.srow >= a) & (self.srow < a + len(r))] - a]; a += len(r)
            for s, w in want: t = cur[s][w == 'out']; rec[(s, w)].append(t.reshape(-1, t.shape[-1])[q].to(BF))
            cur.clear()
        for h in hd: h.remove()
        return {k: torch.cat(v) for k, v in rec.items()}
    def layer(self, l, xs, subs=(), ly=None):
        """one layer over the batches; taps {sub: (in, out)} as rows"""
        ly = ly or self.ws.model.layers[l]; rec = {s: ([], []) for s in subs}; out = []; cur = {}
        hd = [ly.get_submodule(s).register_forward_hook(lambda mod, i, o, s=s: cur.__setitem__(s, (i[0], o))) for s in subs]
        for x, kw, r in zip(xs, self.kw, self.rows):
            out.append(ly(x, **kw).to(BF))
            for s in subs:
                for q in (0, 1): t = cur[s][q]; rec[s][q].append(t.reshape(-1, t.shape[-1])[r].to(BF))
        for h in hd: h.remove()
        return out, {s: (torch.cat(a), torch.cat(b)) for s, (a, b) in rec.items()}
    def run(self, l=0, xs=None, keep=False):
        xs = xs or self.x0; L = [xs]
        for j in range(l, self.ws.model.NL):
            xs, _ = self.layer(j, xs)
            if keep: L.append(xs)
        return L if keep else xs
    def slopes(self, xL, K, seed=0, proj=1.):
        """r [S, H], a [S, K, H]: slope and curvature samples of the KL w.r.t. the raw final residual (before the final norm) at the scored rows"""
        ws, m = self.ws, self.ws.model; gen = torch.Generator(device=ws.dev); gen.manual_seed(seed); x = self.flat(xL)[self.srow]; gain = ws.get_norm_gain(ops.FINAL_NORM).to(ws.dev)
        R, A, kl = [], [], []; a = 0
        for g in self.gold:
            n = len(g)
            if n == 0: continue
            xx = x[a:a+n]; a += n; h = m.fnorm(xx[None])[0]; G, Q, k = head_quads(ws, h, g, K, gen); xf = xx.float(); ir = 1 / xf.pow(2).mean(1, keepdim=True).sqrt(); u = xf * ir / math.sqrt(xf.shape[1])
            def back(V): V = V * gain; return (V - proj * (V * u).sum(-1, keepdim=True) * u) * ir
            R.append(back(G)); u0, ir0 = u, ir; u, ir = u[:, None], ir[:, None]; A.append(back(Q.float()).to(BF)); u, ir = u0, ir0; kl.append(k)
        return torch.cat(R), torch.cat(A), torch.cat(kl)

WR = lambda m, l: "linear_attn.out_proj" if m.layer_types[l] == "linear_attention" else "self_attn.o_proj"

def lens(pk, states, base, l, which, sig=0.2, draws=1, seed=0, ridge=0.02, iso=0.0, xs_ref=None):
    """linear response of the raw final residual to the output of a writer of layer l, by noise injection: each token's writer output y is multiplied by 1 + sig * (random signs), then a ridge
    regression of the change of the final residual on the injected change, toward the identity (the residual stream itself)"""
    ws, m = pk.ws, pk.ws.model; H = 1024; sub = WR(m, l) if which == "a" else "mlp.down_proj"; mod = m.layers[l].get_submodule(sub); gen = torch.Generator(device=ws.dev); gen.manual_seed(1000 * seed + 2 * l + (which == "m"))
    XX = torch.zeros(H, H, device=ws.dev); XY = torch.zeros(H, H, device=ws.dev); vv = 0.; val = [0., 0.]
    for d in range(draws):
        for b, (x, r) in enumerate(zip(states[l], pk.rows)):
            cur = {}
            def hook(md, i, o):
                e = torch.randint(0, 2, o.shape, generator=gen, device=o.device).float() * 2 - 1; f = o.float(); xi = f * e * sig
                if iso: xi = xi + iso * f.pow(2).mean().sqrt() * torch.randn(o.shape, generator=gen, device=o.device)
                y = (f + xi).to(o.dtype); cur["xi"] = y.float() - f; return y
            hd = mod.register_forward_hook(hook); x = m.layers[l](x, **pk.kw[b]).to(BF); hd.remove()
            for j in range(l + 1, m.NL): x = m.layers[j](x, **pk.kw[b]).to(BF)
            xi = cur["xi"].reshape(-1, H)[r]; dy = (x.float() - base[b].float()).reshape(-1, H)[r] - xi
            w = (1 / base[b].float().reshape(-1, H)[r].pow(2).mean(1, keepdim=True).sqrt()); xi, dy = xi * w, dy * w          # the final norm divides by the token's rms: weight rows by it
            XX += xty(xi, xi); XY += xty(xi, dy)
    lam = ridge * XX.diagonal().mean(); M = XX + lam * torch.eye(H, device=ws.dev)
    J = torch.cholesky_solve(XY, torch.linalg.cholesky(M)); return J + torch.eye(H, device=ws.dev)
def point(m, l, w):
    return m.layers[l].get_submodule({"a": WR(m, l), "m": "mlp.down_proj", "ni": "input_layernorm", "nm": "post_attention_layernorm"}[w])

def lens2(pk, st, l0, l, which, sig=0.2, draws=2, ridge=0.02):
    """lens() for a writer (prior: the identity) or a norm output (prior: zero); st = states from layer l0 on"""
    ws, m = pk.ws, pk.ws.model; H = 1024; I = torch.eye(H, device=ws.dev); wr = which in ("a", "m")
    if l == m.NL - 1 and which == "m": return I
    mod = point(m, l, which); gen = torch.Generator(device=ws.dev); gen.manual_seed(97 * l + len(which) + ord(which[-1])); XX = torch.zeros(H, H, device=ws.dev); XY = torch.zeros(H, H, device=ws.dev)
    for d in range(draws):
        for b, r in enumerate(pk.rows):
            cur = {}
            def hook(md, i, o):
                f = o.float(); y = (f * (1 + sig * (torch.randint(0, 2, o.shape, generator=gen, device=o.device).float() * 2 - 1))).to(o.dtype); cur["xi"] = y.float() - f; return y
            hd = mod.register_forward_hook(hook); x = m.layers[l](st[l - l0][b], **pk.kw[b]).to(BF); hd.remove()
            for j in range(l + 1, m.NL): x = m.layers[j](x, **pk.kw[b]).to(BF)
            xi = cur["xi"].reshape(-1, H)[r]; bs = st[-1][b].float().reshape(-1, H)[r]; dy = x.float().reshape(-1, H)[r] - bs
            if wr: dy = dy - xi
            w = 1 / bs.pow(2).mean(1, keepdim=True).sqrt(); xi, dy = xi * w, dy * w; XX += xty(xi, xi); XY += xty(xi, dy)
    J = torch.cholesky_solve(XY, torch.linalg.cholesky(XX + ridge * XX.diagonal().mean() * I)); return J + I if wr else J

def kl_rows(pk, xL):
    m = pk.ws.model; g = pk.ws.gold; x = pk.flat(xL)[pk.srow]; out = []; a = 0
    for r in pk.gold:
        n = len(r)
        if n == 0: continue
        h = m.fnorm(x[a:a+n][None])[0]; a += n; t = g.targets(r, h.device); B = 2048 if h.is_cuda else 64
        out.append(torch.cat([fwsp.klmod.chunk_kl(h[c:c+B], m.head, t[0][c:c+B], t[1][c:c+B], t[2][c:c+B], per_row=True) for c in range(0, n, B)]))
    return torch.cat(out).double()

LAMS = (0.03, 0.1, 0.3, 1., 3., 10., 30., 100.)
def ridge_cv(gs, Ms, ns, lams=LAMS, shrink=1.0):
    """ridge (toward no change) by document-wise cross-validation of the quadratic model; gs / Ms = per-fold sums"""
    g, M, n = sum(gs), sum(Ms), sum(ns); I = torch.eye(len(g), device=g.device); best = (0., None); cvs = []
    for lam in lams:
        v = 0.
        for gf, Mf, nf in zip(gs, Ms, ns):
            A = (M - Mf) / (n - nf); L, info = torch.linalg.cholesky_ex(A + lam * A.diagonal().mean() * I)
            if int(info): v = float("inf"); break
            d = -torch.cholesky_solve(((g - gf) / (n - nf))[:, None], L)[:, 0].clamp(-.3, .3); v += float(gf @ d + .5 * d @ (Mf @ d)) / n
        cvs.append(v)
        if v < best[0]: best = (v, lam)
    if best[1] is None: return None, best, cvs
    A = M / n; d = -torch.cholesky_solve((g / n)[:, None], torch.linalg.cholesky(A + best[1] * A.diagonal().mean() * I))[:, 0]
    return d.clamp(-.3, .3), best, cvs

def block(X, fac, V, J, R, A, fold, Ks, C=8192):
    """one linear least-squares block: channel i of X (times fac) enters the residual through row i of V and the lens J.  Returns per-fold (g, M, n)"""
    nf = int(fold.max()) + 1; P = X.shape[1]; VJ = V @ J if V is not None else J; gs = [torch.zeros(P, device=X.device) for _ in range(nf)]; Ms = [torch.zeros(P, P, device=X.device) for _ in range(nf)]; ns = [0] * nf
    for f in range(nf):
        ix = (fold == f).nonzero()[:, 0]; ns[f] = len(ix)
        for c in range(0, len(ix), C):
            i = ix[c:c+C]; x = X[i].float()
            if fac is not None: x = x * fac(i)
            gs[f] += (x * (R[i] @ VJ.T)).sum(0)
            for k in Ks: q = x * (A[i, k].float() @ VJ.T); Ms[f] += (q.T @ q) * (A.shape[1] / len(Ks))
    return gs, Ms, ns

def update(X, fac, V, J, R, A, d, C=8192):
    VJ = V @ J if V is not None else J
    for c in range(0, len(R), C):
        i = slice(c, c + C); x = X[i].float()
        if fac is not None: x = x * fac(torch.arange(c, min(c + C, len(R)), device=R.device))
        dx = (x * d) @ VJ
        for k in range(A.shape[1]): a = A[i, k].float(); R[i] += a * (a * dx).sum(1, keepdim=True)

def late_sweep(ws, pk, sw, R, A, Js, layers, held, hst, which, fold, step=1.0, big=3000):
    """one pass over `layers`: per block a ridge GN step (ridge by CV), linear update of the slopes, true states carried forward"""
    m = ws.model; S = pk.srow; hk = float(kl_rows(held, held.run(layers[0], hst)).mean()); say(f"held {hk:.5f}")
    for l in layers:
        if time.time() - T0 > 350: say('TIME CUT before layer', l); return pk.run(l, sw), held.run(l, hst), hk
        gdn = m.layer_types[l] == "linear_attention"; pre = f"{m.L}.{l}."; ao = WR(m, l); gz = "linear_attn.in_proj_z" if gdn else "self_attn.q_proj"; log = []; saved = []
        tp = pk.taps(l, sw, [("input_layernorm", "out"), (ao, "in"), (ao, "out"), (gz, "out")])
        def go(tag, X, fac, V, J, put, Ks=None):
            P = X.shape[1]; g, M, n = block(X, fac, V, J, R, A, fold, Ks or (range(A.shape[1]) if P < big else (l % 2, 2 + l % 2) if A.shape[1] >= 4 else (0,))); d, best, cvs = ridge_cv(g, M, n)
            if d is None: log.append(f"{tag} -"); return
            d = d * step; update(X, fac, V, J, R, A, d); saved.append((put, d)); put(d, 1.0); log.append(f"{tag} cv {best[0]*1e4:+.2f}e-4 lam {best[1]} rms {float(d.pow(2).mean().sqrt()):.3f}")
        def sc(key, kind):
            s0 = ws.get_scales(key)[kind == "svh"].float()
            return lambda d, s, idx=None: ws.set_scales(key, **{kind: s0 * (1 + s * d.cpu())})
        def nm(name):
            g0 = ws.get_norm_gain(name); return lambda d, s: ws.set_norm_gain(name, g0 * (1 + s * d.cpu()))
        def qgate(key):
            s0 = ws.get_scales(key)[1].float()
            def put(d, s): v = s0.clone().view(8, 512); v[:, 256:] *= 1 + s * d.cpu().view(8, 256); ws.set_scales(key, svh=v.flatten())
            return put
        sg = lambda z: (lambda i: (lambda t: 1 + t * torch.sigmoid(-t))(z[i].float())); sq = lambda z: (lambda i: (lambda t: t * torch.sigmoid(-t))(z[i].float()))
        if "ni" in which: go("ni", tp[("input_layernorm", "out")], None, None, Js[(l, "ni")], nm(f"{m.LP}layers.{l}.input_layernorm.weight"))
        V = ws.effective_weight(pre + ao, with_suh=True); X, y = tp[(ao, "in")], tp[(ao, "out")]; go("a.suh", X, None, V, Js[(l, "a")], sc(pre + ao, "suh"))
        if gdn: go("a.z", X, sg(tp[(gz, "out")]), V, Js[(l, "a")], sc(pre + gz, "svh"))
        else: go("a.gate", X, sq(tp[(gz, "out")].reshape(-1, 8, 512)[..., 256:].reshape(-1, 2048)), V, Js[(l, "a")], qgate(pre + gz))
        go("a.svh", y, None, None, Js[(l, "a")], sc(pre + ao, "svh")); del X, y, tp; tp = pk.taps(l, sw, [("post_attention_layernorm", "out"), ("mlp.gate_proj", "out"), ("mlp.down_proj", "in"), ("mlp.down_proj", "out")])
        if "nm" in which: go("nm", tp[("post_attention_layernorm", "out")], None, None, Js[(l, "nm")], nm(f"{m.LP}layers.{l}.post_attention_layernorm.weight"))
        V = ws.effective_weight(pre + "mlp.down_proj", with_suh=True); X, y = tp[("mlp.down_proj", "in")], tp[("mlp.down_proj", "out")]
        go("m.suh", X, None, V, Js[(l, "m")], sc(pre + "mlp.down_proj", "suh")); go("m.gate", X, sg(tp[("mlp.gate_proj", "out")]), V, Js[(l, "m")], sc(pre + "mlp.gate_proj", "svh")); go("m.svh", y, None, None, Js[(l, "m")], sc(pre + "mlp.down_proj", "svh")); del X, y, V, tp
        h0 = hk; rd = lambda: float(kl_rows(held, held.run(l, hst)).mean()); h1 = rd(); kept = 1.0; tr = [f"{h1:.5f}"]
        for s in (0.5, 0.2, 0.0):                           # a step that overshoots on the held documents is halved
            if h1 <= h0 + 2e-5: break
            for put, d in saved: put(d, s)
            h1 = rd(); kept = s; tr.append(f"x{s} {h1:.5f}")
        hk = h1; say(f"layer {l}: held {' '.join(tr)} ({h1-h0:+.5f}) | " + "; ".join(log))
        sw, _ = pk.layer(l, sw); hst, _ = held.layer(l, hst); torch.cuda.empty_cache() if ws.dev.type == "cuda" else None
    return sw, hst, hk
class Rows:
    """token rows: a table of changes for the tokens that occur in `packs`, applied to a pack's embeddings and / or to the live head"""
    def __init__(self, ws, ids):
        self.ws = ws; self.u = torch.from_numpy(np.unique(np.concatenate(ids))).long(); self.lut = torch.full((ws.model.head.shape[0],), -1, dtype=torch.long); self.lut[self.u] = torch.arange(len(self.u))
        self.E = ws.model.head[self.u.to(ws.dev)].float()
    def index(self, pk): return [torch.stack([self.lut[torch.as_tensor(np.asarray(pk.ids[i]), dtype=torch.long)] if False else torch.nn.functional.pad(self.lut[torch.from_numpy(np.asarray(pk.ids[i]).astype(np.int64))], (0, L - len(pk.ids[i])), value=-1) for i in ix]).to(self.ws.dev) for ix, L in zip(pk.gr, [x.shape[1] for x in pk.x0])]
    def x(self, pk, D):
        ix = getattr(pk, "tix", None)
        if ix is None: ix = pk.tix = self.index(pk)
        return [(x.float() + torch.where((i >= 0)[..., None], D[i.clamp_min(0)], torch.zeros((), device=D.device))).to(BF) for x, i in zip(pk.x0, ix)]
    def head(self, D):
        h = self.ws.model.head
        for c in range(0, len(self.u), 8192): h[self.u[c:c+8192].to(h.device)] = (self.E[c:c+8192] + (D[c:c+8192] if D is not None else 0)).to(BF)
    def mean(self, tix, e, w=None):
        """sum of rows e per token and counts"""
        S = torch.zeros(len(self.u), e.shape[1], device=e.device); n = torch.zeros(len(self.u), device=e.device); w = torch.ones(len(e), device=e.device) if w is None else w
        for c in range(0, len(e), 65536): S.index_add_(0, tix[c:c+65536], e[c:c+65536].float() * w[c:c+65536, None])
        n.index_add_(0, tix, w); return S, n

def early(pk, xs, layers):
    """states after each of the first layers `layers` (a list of modules), as rows"""
    out = []
    for l, ly in enumerate(layers): xs, _ = pk.layer(l, xs, ly=ly); out.append(pk.flat(xs))
    return out
def emb_lens(ws, pk, rw, sl, x1, passes, sig, seed=0, D=None):
    """average linear response of the state after the layers `sl` to a change of the token's embedding, by noise injection"""
    gen = torch.Generator(device=ws.dev); gen.manual_seed(seed); H = 1024; XX = torch.zeros(H, H, device=ws.dev); XY = torch.zeros(H, H, device=ws.dev); s = sig * float(rw.E.norm(dim=1).median()) / 32; test = None; x0 = pk.x0 if D is None else rw.x(pk, D)
    for p in range(passes + 1):
        xi = [torch.randn(x.shape, device=ws.dev, generator=gen) * s for x in x0]; xs = [(x.float() + q).to(BF) for x, q in zip(x0, xi)]; f = pk.flat([a.float() - b.float() for a, b in zip(xs, x0)])
        for ly in range(len(sl)): xs, _ = pk.layer(ly, xs, ly=sl[ly])
        dy = pk.flat(xs).float() - x1
        if p < passes: XX += xty(f, f); XY += xty(f, dy)
        else: J = torch.linalg.solve(XX + 0.01 * XX.diagonal().mean() * torch.eye(H, device=ws.dev), XY); test = 1 - float((dy - mm(f, J)).pow(2).sum() / dy.pow(2).sum()); idr = float(dy.pow(2).sum() / f.pow(2).sum())
    return J, test, idr

def solve_rows(ws, pk, rw, tix, sl, te, J, C, beta, iters=4, damp=0.6, kap=3., w=0.6, lam=0.02, log=True):
    """per-token embedding change: minimise w |state error after sl|^2 / |state|^2 (token mean, linear response J) + beta * 0.25 * D' C D (what the tied head row costs in nats)"""
    H = 1024; a = w / float(te.float().pow(2).sum(1).mean()); G = a * J @ J.T; P = beta * 0.25 * C; A = G + P + lam * G.diagonal().mean() * torch.eye(H, device=ws.dev); D = torch.zeros(len(rw.u), H, device=ws.dev); tr = []
    for it in range(iters):
        xs = rw.x(pk, D) if it else pk.x0
        for l, ly in enumerate(sl): xs, _ = pk.layer(l, xs, ly=ly)
        e = te.float() - pk.flat(xs).float(); S, n = rw.mean(tix, e); tr.append(round(float(e.pow(2).sum(1).mean()) * a / w, 5)); m = S / (n + kap)[:, None]; del e
        D = D + damp * torch.linalg.solve(A, (a * mm(m, J.T) - mm(D, P + A - G - P)).T).T
    return D, tr
def edit(ws):
    m = ws.model; cpu = ws.dev.type == "cpu"; dev = ws.dev; say("model"); H8 = [i for i in range(400) if i % 8 == 3]; F = [i for i in range(400) if i % 8 != 3]; T = 1024
    if cpu: H8, F, T = [0, 1], [0, 1], 48
    held = Pack(ws, H8, 768 if not cpu else 48); pk = Pack(ws, F, T); mass = torch.zeros(m.head.shape[0], device=dev)
    for r in pk.gold:                                     # tokens the teacher predicts often but that never occur in the fit documents
        if len(r): t = ws.gold.targets(r, dev); mass.index_add_(0, t[0].flatten(), t[1].exp().flatten().float())
    mass[torch.from_numpy(np.unique(np.concatenate(pk.ids)).astype(np.int64)).to(dev)] = 0; extra = mass.topk(12000 if not cpu else 30).indices.cpu().numpy(); n0 = Rows(ws, pk.ids).lut; hid = torch.from_numpy(np.concatenate(held.ids).astype(np.int64)); rw = Rows(ws, list(pk.ids) + [extra]); U = len(rw.u)
    say("types", U, "held positions covered", float((n0[hid] >= 0).float().mean()), "->", float((rw.lut[hid] >= 0).float().mean()), "smallest extra mass", float(mass[torch.from_numpy(extra).to(dev)].min()))
    idx = rw.index(pk); tix = torch.cat([i.reshape(-1)[r] for i, r in zip(idx, pk.rows)]); Nn = torch.bincount(tix, minlength=U).float()
    xh = held.run(); b = kl_rows(held, xh); k0 = float(b.mean()); h = m.fnorm(held.flat(xh)[held.srow][None])[0].float(); C = h.T @ h / len(h); del xh, h; say("held", k0)
    sl = m.layers[0]; tl = fwsp.teacher_layer(ws, 0); te = pk.flat(pk.layer(0, pk.x0, ly=tl)[0]); x1 = pk.flat(pk.layer(0, pk.x0, ly=sl)[0]).float(); J, r2, _ = emb_lens(ws, pk, rw, [sl], x1, 4 if not cpu else 30, .15); del x1; say("lens", r2)
    emb = lambda i, D: (torch.where((i >= 0)[..., None], rw.E[i.clamp_min(0)] + (0 if D is None else D[i.clamp_min(0)]), torch.zeros((), device=dev))).to(BF)
    gen = torch.Generator(device=dev); gen.manual_seed(5); pr = 1 / (Nn + 2); syn = []      # synthetic samples: 15 % of the positions of real contexts get a random token, rare ones more often
    for p in range(5 if not cpu else 2):
        ii = []; pos = []
        for i in idx: a = (torch.rand(i.shape, generator=gen, device=dev) < .15) & (i >= 0); new = torch.searchsorted(pr.cumsum(0), torch.rand(i.shape, generator=gen, device=dev) * pr.sum()).clamp_max(U - 1); ii.append(torch.where(a, new, i)); pos.append(a)
        sel = torch.cat([a.reshape(-1)[r] for a, r in zip(pos, pk.rows)]).nonzero()[:, 0]; tk = torch.cat([i.reshape(-1)[r] for i, r in zip(ii, pk.rows)])[sel]; syn.append((ii, sel, tk, pk.flat(pk.layer(0, [emb(i, None) for i in ii], ly=tl)[0])[sel]))
    say("synthetic samples", sum(len(s[1]) for s in syn))
    def solve(w, beta, om, kap, iters=3, damp=.7):
        a = w / float(te.float().pow(2).sum(1).mean()); G = a * J @ J.T; P = beta * .25 * C; A = G + P + .02 * G.diagonal().mean() * torch.eye(1024, device=dev); D = torch.zeros(U, 1024, device=dev); tr = []
        for it in range(iters):
            e = te.float() - pk.flat(pk.layer(0, [emb(i, D) for i in idx])[0]).float(); tr.append(round(float(e.pow(2).sum(1).mean()) * a / w, 5)); S, n = rw.mean(tix, e); del e
            if om:
                for ii, sel, tk, ts in syn: s2, n2 = rw.mean(tk, ts.float() - pk.flat(pk.layer(0, [emb(i, D) for i in ii])[0])[sel].float()); S += om * s2; n += om * n2
            D = D + damp * torch.linalg.solve(A, (a * mm(S / (n + kap)[:, None], J.T) - mm(D, A - G)).T).T
        return D, tr
    ds = held.sdoc.unique(); best = (k0, None, None)
    for w, beta, om, kap in ((.6, 1., 0., 3.), (.6, 1., .4, 1.), (.6, 2., .4, 1.)):
        D, tr = solve(w, beta, om, kap); o = []
        for f in (.5, .8):
            rw.head(D * f); q = kl_rows(held, held.run(0, rw.x(held, D * f))); rw.head(None); k = float(q.mean()); r = torch.stack([q[held.sdoc == d].mean() / b[held.sdoc == d].mean() for d in ds]); o.append(f"x{f} {k/k0-1:+.2%} (median doc {float(r.median())-1:+.2%}, worse {float((r > 1).float().mean()):.0%})")
            if k < best[0]: best = (k, (D * f).cpu(), (w, beta, om, kap, f))
        say(f"w {w} beta {beta} synthetic {om} kap {kap}: drift {tr} | {'; '.join(o)}")
    if best[1] is None: raise RuntimeError("no gain on the held documents")
    say("kept", best[2], f"{best[0]/k0-1:+.2%}"); ws.set_embedding_rows(rw.u, rw.E.cpu() + best[1])
