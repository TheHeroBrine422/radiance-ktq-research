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

import transformers.models.qwen3_5.modeling_qwen3_5 as q35
from ktqar.wsp import fwsp
GiB = 2 ** 30
def step1(ly, x, conv, S, chunk=8192):
    """a GDN layer at one position for many inputs x [N, D, H] that share the state (conv [N, C, 3], S [N, heads, k, v]) of their row"""
    la = ly.linear_attn; N, D, Hd = x.shape; x = x.to(BF); h = ly.input_layernorm(x); w = la.conv1d.weight.squeeze(1).float()
    q = la.in_proj_qkv(h).float(); q = F.silu((conv.float() * w[None, :, :3]).sum(-1)[:, None] + q * w[:, 3]).to(BF).float()
    q, k, v = (t.reshape(N, D, 16, 128).transpose(1, 2) for t in q.split([2048, 2048, 2048], -1))
    z = la.in_proj_z(h); b = torch.sigmoid(la.in_proj_b(h)).float(); g = torch.exp(-la.A_log.float().exp() * F.softplus(la.in_proj_a(h).float() + la.dt_bias.float()))
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6); q = q / 128 ** 0.5
    b, g = b.transpose(1, 2)[..., None], g.transpose(1, 2)[..., None]; S = S.float()
    o = (q @ S) * g + (q * k).sum(-1, keepdim=True) * b * (v - (k @ S) * g)
    o = la.norm(o.transpose(1, 2).reshape(-1, 128).to(BF), z.reshape(-1, 128)).reshape(N, D, -1); y = x + la.out_proj(o)
    return y + ly.mlp(ly.post_attention_layernorm(y))

def win_states(m, lys, xw):
    """conv / recurrent states of layers 0 .. len(lys)-1 after the windows xw [N, W, H]"""
    c = m.adapter.new_cache(None, 0, False); x = xw.to(BF)
    for ly in lys: x = ly(x, **m.adapter.layer_kwargs(m.rotary[x.device], x[:, :, :1], 0, c))
    return [(c.next[("conv", l)], c.next[("rec", l)]) for l in range(len(lys))]

def through(lys, x, st):
    for ly, (c, S) in zip(lys, st): x = step1(ly, x, c, S)
    return x

class Ctx:
    """R windows of W real tokens before a token: its own occurrences in the documents when there are enough, random places otherwise"""
    def __init__(s, idl, R, W, V, dev, seed=0):
        s.R, s.W, s.V = R, W, V; ids = torch.cat([i for i in idl if len(i) > W + 1]).cpu(); ok = torch.cat([torch.arange(len(i)) >= W for i in idl if len(i) > W + 1])
        s.ids = ids; s.p = ok.nonzero()[:, 0]; s.gen = torch.Generator().manual_seed(seed); s.p = s.p[torch.randperm(len(s.p), generator=s.gen)]; t = ids[s.p]; s.o = torch.argsort(t, stable=True); s.n = torch.bincount(t, minlength=V); s.a = torch.cumsum(s.n, 0) - s.n; s.dev = dev
    def get(s, toks):
        P = s.p[torch.randint(0, len(s.p), (len(toks), s.R), generator=s.gen)]
        for i, t in enumerate(toks.tolist()):
            n = min(int(s.n[t]), s.R)
            if n: P[i, :n] = s.p[s.o[int(s.a[t]):int(s.a[t]) + n]]
        return s.ids[P[..., None] + torch.arange(-s.W, 0)].to(s.dev)       # [B, R, W]

def solve_rows(ws, toks, T, W0, ctx, C, c0=0.38, rho=1.0, K=1, B=8, iters=2, tmax=1e9, mus=(0.02, 0.2, 2.0), eps=0.02, cg=40, G=None):
    """per token v: delta = argmin c0 E_ctx |S(T_v + delta) - Teacher(W0_v)|^2 + rho/2 delta' C delta, S = the student's layers 0..K-1 at the token's own position; damped Gauss-Newton with a
    finite-difference Jacobian, steps accepted on the true (nonlinear) cost. -> delta [n, H], stats"""
    m = ws.model; dev = m.devs[-1]; SL = [m.layers[l] for l in range(K)]; TL = [fwsp.teacher_layer(ws, l) for l in range(K)]; H = 1024; R = ctx.R
    lc, Q = torch.linalg.eigh((rho * C).double().cpu()); lc, Q = lc.clamp_min(0).float().to(dev), Q.float().to(dev); Cr = (rho * C).float(); I = torch.eye(H, device=dev); out = torch.zeros(len(toks), H, device=dev); E0 = torch.zeros(len(toks), device=dev); E1, HC, ET = E0.clone(), E0.clone(), E0.clone(); done = 0
    per = H // R
    for c in range(0, len(toks), B):
        if time.time() - T0 > tmax: say("time guard in solve_rows at", c); break
        tk = toks[c:c + B].to(dev); b = len(tk); w = ctx.get(tk).reshape(b * R, -1); sS = win_states(m, SL, T[w]); sT = win_states(m, TL, W0[w]); x0 = T[tk].float()
        y = through(TL, W0[tk].repeat_interleave(R, 0)[:, None], sT).float()                                          # [bR, 1, H]
        f = lambda d: through(SL, (x0[:, None] + d).repeat_interleave(R, 0), sS).float() - y                          # d [b, D, H] -> [bR, D, H]
        cost = lambda r, d: c0 * r.pow(2).sum(-1).view(b, R, -1).mean(1) + 0.5 * ((d @ Cr) * d).sum(-1)
        r = f(torch.zeros(b, 1, H, device=dev)); d = torch.zeros(b, 1, H, device=dev); best = cost(r, d); e0 = r.pow(2).sum(-1).view(b, R).mean(1); em = r.view(b, R, H).mean(1)
        X = x0.repeat_interleave(R, 0)[:, None] + eps * I.view(1, R, per, H).expand(b, R, per, H).reshape(b * R, per, H)
        J = ((through(SL, X, sS).float() - y - r) / eps).view(b, H, H); s = c0 * J.pow(2).sum(-1).mean(1)                                             # dh = delta @ J
        for it in range(iters):
            rhs = -c0 * 2 * (J @ em[..., None])[..., 0] - (d[:, 0] @ Cr); cand = []
            if G is not None: rhs = rhs - G[c:c + b]
            for mu in mus:
                P = 1 / (lc[None] + 2 * s[:, None] + mu); z_ = lambda r_: ((r_ @ Q) * P) @ Q.T; A = lambda p: 2 * c0 * (J @ (p[:, None] @ J).transpose(1, 2))[..., 0] + p @ Cr + mu * p
                x = torch.zeros(b, H, device=dev); q = rhs.clone(); z = z_(q); p = z.clone(); rz = (q * z).sum(1, keepdim=True)
                for _ in range(cg): Ap = A(p); al = rz / (p * Ap).sum(1, keepdim=True).clamp_min(1e-30); x = x + al * p; q = q - al * Ap; z = z_(q); rn = (q * z).sum(1, keepdim=True); p = z + rn / rz.clamp_min(1e-30) * p; rz = rn
                cand += [d[:, 0] + x, d[:, 0] + 0.5 * x]
            D = torch.stack(cand + [d[:, 0]], 1); D = (x0[:, None] + D).to(BF).float() - x0[:, None]; r = f(D); k = cost(r, D)
            if G is not None: k = k + (D * G[c:c + b, None]).sum(-1)
            i = k.argmin(1); d = D[torch.arange(b), i][:, None]; r = r.view(b, R, -1, H)[torch.arange(b), :, i]; em = r.mean(1)
        out[c:c + b] = d[:, 0]; E0[c:c + b] = e0; E1[c:c + b] = r.pow(2).sum(-1).mean(1); HC[c:c + b] = 0.5 * ((d[:, 0] @ Cr) * d[:, 0]).sum(-1); done = c + b
    return out, dict(done=done, e0=E0, e1=E1, head=HC)
def table_x0(s, T):
    out = []
    for ix in s.gr: out.append(B_.pad({i: T[s.idl[i]] for i in ix}, ix, s.dev))
    return out
def with_ids(s):
    g = s.ws.gold; o = [int((s.row_doc == i).sum()) for i in range(len(s.docs))]
    s.idl = [torch.as_tensor(g.ids(d, 0, n), dtype=torch.long, device=s.dev) for d, n in zip(s.docs, o)]; return s
def teacher_table(ws):
    m = ws.model; n = m.adapter.head_key(m.LP, m.wmap)
    from safetensors import safe_open
    with safe_open(f"{m.dir}/{m.wmap[n]}", "pt", device="cpu") as f: return f.get_tensor(n).to(BF).to(m.devs[-1])
off = lambda *o: [i for i in range(400) if i % 10 in o]
def gini_C(s, h, T, chunk=1024):
    """second moment of the final hidden state weighted by 1 - sum q^2: the average curvature of a table row's logit"""
    C = torch.zeros(1024, 1024, device=s.dev); n = 0
    for c in range(0, s.N, chunk):
        hh = h[s.sc[c:c + chunk]]; q = torch.softmax(F.linear(hh, T).float(), -1); w = 1 - q.pow(2).sum(-1); hf = hh.float(); C += (hf * w[:, None]).T @ hf; n += len(hh)
    return C / n
SKIP, NMAX, TMAX = 2048, 60000, 280
def expected_use(idl, VS):
    """expected future use of every token from its count in the fit documents and its id (merge order), learnt from one half of the documents to the other"""
    a, b = (torch.bincount(torch.cat(idl[k::2]), minlength=VS).double() for k in (0, 1)); f = a + b; bk = torch.log2(torch.arange(VS).double() + 1024).sub(10).mul(4).long(); out = f - 0.5; nb = int(bk.max()) + 1
    for c in range(3):
        num, den = torch.zeros(nb).double(), torch.zeros(nb).double()
        for x, y in ((a, b), (b, a)): q = x == c; num.index_add_(0, bk[q], y[q].clamp_max(20)); den.index_add_(0, bk[q], torch.ones(int(q.sum())).double())
        r = (num + 0.01) / (den + 1); q = f == c; out[q] = r[bk[q]]; print("   seen", c, "times, expected use by id bucket", [round(float(v), 3) for v in r])
    return out
def edit(ws):
    m = ws.model; dev = m.devs[-1]; cpu = dev.type == "cpu"; T1 = m.head; W0 = teacher_table(ws); g = ws.gold; VS = len(W0)
    A = with_ids(Set(ws, off(1), 512)); C = gini_C(A, A.run(0, A.x0), T1); del A
    pool = [torch.as_tensor(g.ids(i, 0, g.ntok(i)), dtype=torch.long) for i in (range(400) if not cpu else range(3))]; f = torch.bincount(torch.cat(pool), minlength=VS)
    use = expected_use(pool, VS); o = use.argsort(descending=True, stable=True); toks = o[SKIP:SKIP + NMAX] if not cpu else o[SKIP:SKIP + 16]; say("distinct tokens seen", int((f > 0).sum()), "chosen", len(toks), "of them never seen", int((f[toks] == 0).sum()))
    ctx = Ctx(pool, 4, 15, VS, dev); d, s = solve_rows(ws, toks, T1, W0, ctx, C, c0=0.25, K=1, B=8, iters=1, cg=15, mus=(0.05, 0.5), tmax=TMAX); n = s["done"]; sync()
    say("done", n, "share of the fit positions", float(f[toks[:n]].sum() / f.sum()), "never seen", int((f[toks[:n]] == 0).sum()))
    for a in range(0, n, max(n // 8, 1)): q = slice(a, min(a + max(n // 8, 1), n)); print("   rank", a, "error", round(float(s["e0"][q].mean()), 4), "->", round(float(s["e1"][q].mean()), 4), "head cost", round(float(s["head"][q].mean()), 5), "|d|2", round(float(d[q].pow(2).sum(1).mean()), 5))
    td = toks[:n].to(dev); v = (T1[td].float() + d[:n]).cpu(); ok = torch.isfinite(v).all(1); say("finite rows", int(ok.sum())); ws.set_embedding_rows(toks[:n][ok], v[ok])
