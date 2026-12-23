import torch, time, json, math, numpy as np
from ktqar.wsp import fwsp, ops
from ktqar.wsp.batch import kwargs, BF, run_layer, groups, pad
from ktquant_vjp.loss import chunk_kl
T0 = time.time()
def tick(s): print(f"[{time.time()-T0:6.1f}s] {s}", flush=True)
def orig_table(m): return torch.from_numpy(np.ascontiguousarray(m.emb)).view(BF).to(m.devs[0])
def states(table, idl): return [table[torch.from_numpy(np.asarray(t)).to(table.device)].clone() for t in idl]
def forward(m, table, idl, collect=None):
    """final-norm hidden states per token list, embedding rows read from `table` (fast path of model.embed)"""
    hs = states(table, idl); out = [None] * len(hs)
    for ix in groups([len(h) for h in hs]):
        x = pad(hs, ix, m.dev_of[0]); kw = kwargs(m, x, x.device)
        for ly in m.layers: x = ly(x, **kw)
        x = m.fnorm(x)
        for b, i in enumerate(ix): out[i] = x[b, :len(hs[i])].clone()
    return out
class Ev:
    """KL per document of (input table, head table) on fixed documents"""
    def __init__(s, ws, docs, cap):
        s.ws, s.m, g = ws, ws.model, ws.gold; s.docs = docs; s.ids = [g.ids(i, 0, min(g.ntok(i), cap)) for i in docs]; dev = s.m.devs[-1]
        s.t = []
        for i, t in zip(docs, s.ids):
            j, r = g.scored(i, 0, len(t)); s.t.append((torch.from_numpy(j).to(dev), g.targets(r, dev)) if len(j) else None)
        s.cat = [g.docs[i].get("category", "?") for i in docs]
    def head(s, H, W):
        k, n = [], []
        for h, t in zip(H, s.t):
            if t is None: k.append(0.0); n.append(0); continue
            h = h[t[0]]; tid, tlp, pt = t[1]; k.append(float(sum(chunk_kl(h[a:a + 2048], W, tid[a:a + 2048], tlp[a:a + 2048], pt[a:a + 2048], per_row=True).double().sum() for a in range(0, len(h), 2048)))); n.append(len(h))
        return np.array(k), np.array(n)
    def __call__(s, tin, W=None, name="", base=None):
        H = forward(s.m, tin, s.ids); r = s.head(H, tin if W is None else W); s.show(name, r, base); return r, H
    def show(s, name, r, base=None):
        k, n = r; v = k.sum() / n.sum(); line = f"{name}: KL {v:.5f}"
        if base is not None:
            ok = n > 0; q = k[ok] / np.maximum(base[0][ok], 1e-9); line += f" ({v/(base[0].sum()/n.sum())-1:+.2%}; median doc {np.median(q)-1:+.2%}; worse {np.mean(q>1):.2f})"
        tick(line)
def teacher_final(ws, table, idl):
    """final-norm hidden states of the original model"""
    m = ws.model; hs = states(table, idl)
    for l in range(m.NL): tl = fwsp.teacher_layer(ws, l); hs = run_layer(m, tl, l, hs)[0]; del tl
    G = orig_norm(ws).to(m.devs[-1]); out = []
    for h in hs: h = h.float(); out.append((h * torch.rsqrt(h.pow(2).mean(1, keepdim=True) + 1e-6) * G).to(BF))
    return out
def orig_norm(ws):
    from safetensors import safe_open
    m = ws.model; n = f"{m.LP}norm.weight"
    with safe_open(f"{m.dir}/{m.wmap[n]}", "pt", device="cpu") as f: w = f.get_tensor(n).float()
    cur, raw = ws.get_norm_gain(n), ws.get_param(n)          # gain convention: 1 + w when zero-centred
    return 1.0 + w if float((cur - raw).mean()) > 0.5 else w
def gram(a, b=None):
    b = a if b is None else b; return sum(x.float().T @ y.float() for x, y in zip(a.split(8192), b.split(8192))).double()
class Params:
    """additive coordinates on log scales: item = (key, kind, vec), kind in suh / svh / norm (log gain) or dt (shift)"""
    def __init__(s, ws):
        s.ws = ws; s.sc = {k: dict(zip(("suh", "svh"), ws.get_scales(k))) for k in ws.keys}; s.nm = {}
    def _norm(s, n, kind):
        if n not in s.nm: s.nm[n] = s.ws.get_param(n) if kind == "dt" else s.ws.get_norm_gain(n)
        return s.nm[n]
    def live(s, items, a):
        for key, kind, v in items:
            v = v.float().cpu()
            if kind in ("suh", "svh"): s.ws.model.set_scales_live(key, **{kind: s.sc[key][kind] * torch.exp(a * v)})
            else: s.put(key, kind, a * v)
    def put(s, key, kind, d):
        b = s._norm(key, kind)
        if kind == "dt": s.ws.set_param(key, b + d)
        else: s.ws.set_norm_gain(key, b * torch.exp(d))
    def set(s, dirs, alpha):
        tot = {}
        for d, a in zip(dirs, alpha):
            for key, kind, v in d["items"]: tot[(key, kind)] = tot.get((key, kind), 0) + float(a) * v.float().cpu()
        for (key, kind), v in tot.items():
            v = v.clamp(-0.5, 0.5) if kind != "dt" else v
            if kind in ("suh", "svh"): s.ws.set_scales(key, **{kind: s.sc[key][kind] * torch.exp(v)})
            else: s.put(key, kind, v)

def solve(H, g, lam):
    s = H.diagonal().clamp_min(1e-12).sqrt(); C = H / s[:, None] / s[None]
    return -torch.linalg.solve(C + lam * torch.eye(len(s), dtype=H.dtype, device=H.device), g / s) / s
def quad(H, g, a): return float(g @ a + 0.5 * a @ H @ a)

def pick(ws, n, L, seed, ok_i):
    g = ws.gold; ok = [i for i in range(400) if ok_i(i) and g.ntok(i) >= L and len(g.scored(i, 0, L)[0]) >= L // 8]; np.random.default_rng(seed).shuffle(ok); return sorted(ok[:n])
def make_dirs(ws, docs, L):
    m = ws.model; prop = fwsp.TwinPropagator(ws, docs, L); D = []; cl = lambda v: v.nan_to_num(0).clamp(-0.5, 0.5).cpu(); rms = lambda t: t.pow(2).mean(0).sqrt().clamp_min(1e-9)
    ls = lambda s, t: cl(((t * s).sum(0) / s.pow(2).sum(0).clamp_min(1e-9)).clamp(0.3, 2).log()); mo = lambda s, t: cl((rms(t) / rms(s)).log()); ce = lambda v: v - v.mean()
    for l in range(m.NL):
        T = prop.taps(l); P = f"{m.L}.{l}."; at = m.layer_types[l] != "linear_attention"; o = "self_attn.o_proj" if at else "linear_attn.out_proj"; rd = "self_attn.q_proj" if at else "linear_attn.in_proj_qkv"; dn, gt = "mlp.down_proj", "mlp.gate_proj"
        def add(tier, nm, *items, step=2.0): D.append(dict(name=f"{l}.{nm}", l=l, tier=tier, items=list(items), step=step))
        U = lambda s: torch.full((len(ws.get_scales(P + s)[1]),), 0.05); N = f"{m.LP}layers.{l}."
        t = T[P + rd]; add(1, "n1.L", (N + "input_layernorm.weight", "norm", ce(ls(t.xs, t.xt)))); t = T[P + gt]; add(1, "n2.L", (N + "post_attention_layernorm.weight", "norm", ce(ls(t.xs, t.xt))))
        for k, a in ((o, "o"), (dn, "down")):
            t = T[P + k]; xs, xt, ys, yt = t.xs, t.xt, t.ys, t.yt; L_ = ls(xs, xt); add(1, a + ".inL", (P + k, "suh", ce(L_))); add(3, a + ".inP", (P + k, "suh", mo(xs, xt))); add(2, a + ".P", (P + k, "svh", mo(ys, yt))); add(2, a + ".U", (P + k, "svh", U(k)))
        add(2, "gate.U", (P + gt, "svh", U(gt)))
        if at: add(3, "q.L", (P + rd, "svh", ce(ls(T[P + rd].ys, T[P + rd].yt)))); add(3, "v.U", (P + "self_attn.v_proj", "svh", U("self_attn.v_proj")))
        else: add(2, "z.U", (P + "linear_attn.in_proj_z", "svh", U("linear_attn.in_proj_z"))); add(3, "qkv.L", (P + rd, "svh", ce(ls(T[P + rd].ys, T[P + rd].yt))))
        del T, t, xs, xt, ys, yt; prop.advance(l)
    print("drift", " ".join(f"{x:.3f}" for x in prop.drift)); return D
class FD:
    """fixed token block; responses of the restricted-vocabulary log-probs to finite changes, forward passes only"""
    def __init__(s, ws, docs, L, W, K=64, maxrows=20000, per=8192):
        s.ws, s.m = ws, ws.model; m, g = s.m, ws.gold; s.dev = dev = m.devs[-1]; B = max(1, per // L); H = [W[torch.from_numpy(np.array(g.ids(i, 0, L))).to(dev)] for i in docs]; s.h0 = [torch.stack(H[c:c + B]) for c in range(0, len(H), B)]; sel, dd, T = [], [], []
        for a, i in enumerate(docs): j, r = g.scored(i, 0, L - 1); sel.append(a * L + j); dd.append(np.full(len(j), a)); T.append(g.targets(r, dev))
        sel = np.concatenate(sel); dd = np.concatenate(dd); tid, tlp = (torch.cat([t[q] for t in T]) for q in range(2)); k = np.sort(np.random.default_rng(1).permutation(len(sel))[:maxrows]); kt = torch.from_numpy(k).to(dev); tid, tlp = tid[kt], tlp[kt]
        s.sel, s.dd = torch.from_numpy(sel[k]).to(dev), torch.from_numpy(dd[k]).to(dev); s.U = torch.unique(tid[:, :K]); s.W = W[s.U]; s.ti = torch.searchsorted(s.U, tid[:, :K]); p = tlp[:, :K].exp(); s.pt = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); s.K = K; s.n = len(k)
    def layer(s, l, xs): return [s.m.layers[l](x, **kwargs(s.m, x, s.dev)) for x in xs]
    def head(s, xs):
        h = torch.cat([s.m.fnorm(x).reshape(-1, x.shape[-1]) for x in xs])[s.sel]; out = []
        for c in range(0, len(h), 4096): z = (h[c:c + 4096] @ s.W.T).float(); z -= torch.logsumexp(z, -1, keepdim=True); q = z.gather(1, s.ti[c:c + 4096]); out.append(torch.cat([q, torch.log((1 - q.exp().sum(1, keepdim=True)).clamp_min(1e-6))], 1))
        return torch.cat(out)
    def kl(s, lq): return (s.pt * (s.pt.log().clamp_min(-30) - lq)).sum(1)
    def run(s, l, xs=None):
        xs = s.h[l] if xs is None else xs
        for j in range(l, s.m.NL): xs = s.layer(j, xs)
        return s.head(xs)
    def cache(s):
        s.h = [s.h0]
        for l in range(s.m.NL): s.h.append(s.layer(l, s.h[-1]))
        lq = s.head(s.h[-1]); s.w = (0.5 * (lq.exp() + s.pt)).sqrt(); s.kl0 = s.kl(lq); s.b = {}; s.gen = torch.Generator(s.dev).manual_seed(0)
    def base(s, l):
        """baseline from layer l on, averaged over two passes with re-rolled rounding; v = one pass's rounding noise (Fisher metric)"""
        if l not in s.b:
            a, b = (s.run(l, [(x.float() * (1 + 3e-3 * torch.randn(x.shape, device=s.dev, generator=s.gen))).to(BF) for x in s.h[l]]) for _ in range(2)); s.b[l] = (0.5 * (a + b), 0.5 * (s.kl(a) + s.kl(b)), (((a - b) * s.w).pow(2).sum(1) / 2))
        return s.b[l]
def measure(fd, par, D, limit):
    J, dk, done = [], [], []; t = time.time()
    for i, d in enumerate(D):
        if time.time() - t > limit: tick(f"stopped at direction {i} of {len(D)}"); break
        b, k0, _ = fd.base(d["l"]); par.live(d["items"], d["step"]); lq = fd.run(d["l"]); par.live(d["items"], 0.0); J.append((((lq - b) * fd.w) / d["step"]).half()); dk.append((fd.kl(lq) - k0) / d["step"]); done.append(d)
    tick(f"{len(done)} directions, {(time.time()-t)/max(len(done),1):.2f} s each"); return J, dk, done
def normal(fd, J, dk, D, mask):
    r = torch.nonzero(mask)[:, 0]; n = len(J); A = torch.stack([j[r].reshape(-1) for j in J]); H = torch.zeros(n, n, dtype=torch.float64, device=A.device)
    for c in range(0, A.shape[1], 1 << 18): a = A[:, c:c + (1 << 18)].float(); H += (a @ a.T).double()
    H /= len(r); st = torch.tensor([d["step"] for d in D], dtype=torch.float64, device=A.device); ly = torch.tensor([d["l"] for d in D], device=A.device); v = torch.stack([fd.b[int(l)][2][r].double().mean() for l in ly]); raw = H.diagonal().clone()
    Hs = H - (ly[:, None] == ly[None]) * 0.5 * v[:, None] / st[:, None] / st[None]; dg = torch.maximum(raw - 1.5 * v / st ** 2, 0.2 * raw); g = torch.stack([d[r].double().mean() for d in dk]) - 0.5 * st * dg; Hs = Hs.clone(); Hs.diagonal().copy_(dg + 0.5 * v / st ** 2); return Hs, g, len(r)
def report(fd, J, dk, D):
    h = fd.dd % 2 == 0; HA, gA, nA = normal(fd, J, dk, D, h); HB, gB, nB = normal(fd, J, dk, D, ~h); H = (HA * nA + HB * nB) / (nA + nB); g = (gA * nA + gB * nB) / (nA + nB); best = None
    for lam in (0.03, 0.1, 0.3, 1.0, 3.0):
        a, c = solve(HA, gA, lam), solve(HB, gB, lam); cv = 0.5 * (quad(HB, gB, a) + quad(HA, gA, c)); print(f"lam {lam}: cross-half {cv:+.5f} fit {quad(H, g, solve(H, g, lam)):+.5f}"); best = (cv, lam) if best is None or cv < best[0] else best
    lam = best[1]; a = solve(H, g, lam); kinds = {}
    for i, d in enumerate(D): kinds.setdefault(d["name"].split(".", 1)[1], []).append(i)
    def cvs(ix): jx = torch.tensor(ix, device=H.device); s = lambda X: X[jx][:, jx]; return 0.5 * (quad(s(HB), gB[jx], solve(s(HA), gA[jx], lam)) + quad(s(HA), gA[jx], solve(s(HB), gB[jx], lam)))
    for k, ix in kinds.items():
        rest = [i for i in range(len(D)) if i not in set(ix)]; jx = torch.tensor(ix, device=H.device); G1, H1 = float(g[jx].sum()), float(H[jx][:, jx].sum()); print(f"{k:8s} n {len(ix):2d} alone {cvs(ix):+.5f}; lost without {cvs(rest)-best[0] if rest else 0:+.5f}; shared strength {-G1/H1:+.2f} gives {-G1*G1/2/H1:+.5f}; mean coef {float(a[jx].mean()):+.2f}; median curvature/noise {float((H.diagonal()[jx]/torch.tensor([float(fd.b[D[i]['l']][2].mean())/D[i]['step']**2 for i in ix], device=H.device)).median()):.1f}")
    return a
class RowFit:
    """token rows R of the tied table by closed-form Newton steps (softmax regression on the student's final states), with a prior K over tokens (independent + shared through the
    original rows' similarity) and the input side's quadratic (the row also feeds layer 0: d_t = mean error the first layer makes on token t, M = its mean linear response)"""
    def __init__(s, ws, docs, cap, M, To, max_rows=None):
        s.ws, m, g = ws, ws.model, ws.gold; s.dev = dev = m.devs[-1]; s.To = To; s.V, s.H = To.shape
        s.ids = [np.array(g.ids(i, 0, min(g.ntok(i), cap))) for i in docs]; hs = forward(m, To, s.ids); h, rows = [], []
        mass = torch.zeros(s.V, device=dev); s.c = torch.zeros(s.V, device=dev)
        for i, x in zip(docs, hs):
            j, r = g.scored(i, 0, len(x)); rows.append(r)
            if not len(j): continue
            h.append(x[torch.from_numpy(j).to(dev)]); tid, tlp, _ = g.targets(r, dev); p = tlp.exp(); mass.index_add_(0, tid.flatten(), p.flatten()); s.c.index_add_(0, tid.flatten(), (p * (1 - p)).flatten())
        del hs; s.h = torch.cat(h); del h; s.N = N = len(s.h); s.R = mass.topk(M).indices.sort().values; s.M = M; pos = torch.full((s.V,), -1, dtype=torch.long, device=dev); pos[s.R] = torch.arange(M, device=dev)
        s.W = To[s.R].float(); s.lse, s.rest, s.PT = torch.empty(N, device=dev), torch.empty(N, device=dev), torch.empty(N, M, dtype=torch.half, device=dev); o = 0
        for i, r in zip(docs, rows):
            for c in range(0, len(r), 1024):
                tid, tlp, pt = g.targets(r[c:c + 1024], dev); k = len(tid); z = (s.h[o:o + k] @ To.T).float(); l = torch.logsumexp(z, -1, keepdim=True); z -= l
                p = tlp.exp(); tl = pt.clamp_min(0)[:, None]; tot = p.sum(1, keepdim=True) + tl; st = (1 - z.gather(1, tid).exp().sum(1, keepdim=True)).clamp_min(1e-6)
                q = z[:, s.R].exp() * (tl / tot / st); a = pos[tid]; keep = a >= 0; rr = torch.arange(k, device=dev)[:, None].expand_as(a)[keep]; q[rr, a[keep]] = (p / tot)[keep]; s.PT[o:o + k] = q.half()
                z[:, s.R] = float("-inf"); s.rest[o:o + k] = torch.logsumexp(z, -1); s.lse[o:o + k] = l[:, 0]; o += k; del z
        s.S = (gram(s.h) / N).float(); s.n = torch.bincount(torch.from_numpy(np.concatenate(s.ids)), minlength=s.V).to(dev).float(); tick(f"row data: {N} scored rows, {M} token rows, original mass on them {float(s.PT.float().sum() / N):.3f}")
    def chunks(s, k=16384): return [slice(c, min(c + k, s.N)) for c in range(0, s.N, k)]
    def kernel(s, r):
        X = s.W - s.W.mean(0); X = X / X.norm(dim=1, keepdim=True); return torch.eye(s.M, device=s.dev, dtype=torch.float64) + r * (X @ X.T).double()
    def solve(s, t, r, inp=None, newton=2, cg=12, tol=1e-3):
        """t: prior strength relative to the states' mean energy; r: shared share of the prior; inp = (weight, d [M, H], M map) or None"""
        dev = s.dev; ev = torch.linalg.eigvalsh(s.S.double()); lam = t * float(ev[:-8].mean()); K = s.kernel(r); Ki = (lam * torch.linalg.inv(K)).float(); D = torch.zeros(s.M, s.H, device=dev)
        if inp is not None: b, d, Mp = inp; MM = Mp @ Mp.T; f = (2 * b * s.n[s.R] / s.N)[:, None]; dM = d @ Mp.T
        x0 = None
        for it in range(newton):
            g = Ki @ D; P = torch.empty(s.N, s.M, dtype=torch.half, device=dev); cv = torch.zeros(s.M, device=dev); G = torch.zeros(s.M, s.H, device=dev); obj = 0.0; WD = (s.W + D).T
            for c in s.chunks():
                h = s.h[c].float(); z = h @ WD - s.lse[c, None]; z -= torch.logaddexp(s.rest[c], torch.logsumexp(z, -1))[:, None]; z = z.exp_(); P[c] = z.half(); cv += (z * (1 - z)).sum(0); G += (z - s.PT[c].float()).T @ h
            g = g + G / s.N; cv = cv / s.N + 1e-9
            if inp is not None: g = g + f * (dM + D @ MM)
            if it == 0:
                q = cv.double().sqrt(); L, U = torch.linalg.eigh(q[:, None] * K * q[None] / lam); U = U.float(); iL = (1 / L.clamp_min(1e-12)).float(); S2 = s.S.double()
                if inp is not None: S2 = S2 + float(f.sum() / cv.sum()) * MM.double()
                sv, Q = torch.linalg.eigh(S2); sv, Q = sv.float().clamp_min(0), Q.float(); q = q.float()[:, None]
            pre = lambda v: ((U @ ((U.T @ (v / q) @ Q) / (iL[:, None] + sv[None]))) @ Q.T) / q
            def Hv(x):
                o = Ki @ x; a = torch.zeros_like(x); xT = x.T
                for c in s.chunks(): h = s.h[c].float(); p = P[c].float(); y = h @ xT; y -= (p * y).sum(1, keepdim=True); y *= p; a += y.T @ h
                o += a / s.N; return o if inp is None else o + f * (x @ MM)
            x = torch.zeros_like(D); res = -g; z = pre(res); p = z; rz = (res * z).sum(); r0 = float(rz)
            for i in range(cg):
                Ap = Hv(p); al = rz / (p * Ap).sum(); x += al * p; res -= al * Ap; z = pre(res); nn = (res * z).sum()
                if float(nn) < tol * r0: break
                p = z + (nn / rz) * p; rz = nn
            D = D + x; del P
        tick(f"    t {t:g} shared {r:g} input {0 if inp is None else round(inp[0], 6)}: {i+1} CG steps, relative row change median {float((D.norm(dim=1)/s.W.norm(dim=1)).median()):.4f}"); return D
def first_layer(ws, To, idl, extra_types=None, seed=0):
    """token-wise mean error of layer 0 (student minus original, same input rows) with shrinkage, and layer 0's mean linear response"""
    m = ws.model; dev = m.devs[0]; V, H = To.shape; rng = np.random.default_rng(seed); base0 = np.concatenate(idl); na = len(base0); types = np.unique(base0) if extra_types is None else np.union1d(base0, extra_types)
    rep = np.concatenate([rng.permutation(types) for _ in range(2)]); rep = rep[:len(rep) // 4 * 4]; syn = np.resize(base0, 4 * len(rep)).copy(); pos = np.arange(3, len(syn), 4); syn[pos] = rep; mask = np.zeros(len(syn), bool); mask[pos] = True
    allt = torch.from_numpy(types).to(dev); lk = torch.full((V,), -1, dtype=torch.long, device=dev); lk[allt] = torch.arange(len(allt), device=dev); U = len(allt); mu = torch.zeros(U, H, device=dev); n = torch.zeros(U, device=dev); sq = 0.0; mun = None; tl = fwsp.teacher_layer(ws, 0); ref = 0.0
    def go(seqs, w, sel=None):
        nonlocal ref
        for c in range(0, len(seqs), 100):
            q = seqs[c:c + 100]; hs = states(To, q); a = torch.cat(run_layer(m, m.layers[0], 0, hs)[0]).float(); b = torch.cat(run_layer(m, tl, 0, hs)[0]).float(); t = lk[torch.from_numpy(np.concatenate(q)).to(dev)]; e = a - b
            if sel is None: ref += float(b.pow(2).sum()) / na
            else: k = torch.from_numpy(np.concatenate(sel[c:c + 100])).to(dev); t, e = t[k], e[k]
            mu.index_add_(0, t, w * e); n.index_add_(0, t, torch.full((len(t),), float(w), device=dev))
    go(idl, 1.0); go([syn[c:c + 512] for c in range(0, len(syn), 512)], 0.3, [mask[c:c + 512] for c in range(0, len(syn), 512)]); d = mu / (n + 0.3)[:, None]
    G2 = R = 0; gen = torch.Generator(dev).manual_seed(0)
    for c in range(0, len(idl), 100):
        hs = states(To, idl[c:c + 100]); x = torch.cat(hs).float(); sg = 0.1 * x.pow(2).mean(0).sqrt(); hp = [(h.float() + torch.randn(h.shape, device=dev, generator=gen) * sg).to(BF) for h in hs]; e = torch.cat(hp).float() - x
        y = torch.cat(run_layer(m, m.layers[0], 0, hp)[0]).float() - torch.cat(run_layer(m, m.layers[0], 0, hs)[0]).float(); G2 = G2 + (e.T @ e).double(); R = R + (e.T @ y).double()
    Mp = torch.linalg.solve(G2 + 1e-6 * G2.diagonal().mean() * torch.eye(H, device=dev, dtype=torch.float64), R); full = torch.zeros(V, dtype=torch.long, device=dev) - 1; full[allt] = torch.arange(U, device=dev); tick(f"first layer: {U} types, reference energy {ref:.4g}"); return dict(d=d, types=allt, look=full, Mp=Mp.float(), ref=ref)
def tail_rows(rf, fl, s, skip):
    """input-side correction for the types outside the fitted rows: closed form, head cost = 1/2 (c/f) delta S delta'"""
    t = fl["types"]; t = t[~torch.isin(t, skip)]; dev = t.device; M = fl["Mp"].double(); H = len(M); B = M @ M.T; B.diagonal().add_(1e-2 * B.diagonal().mean()); L = torch.linalg.cholesky(B); Q0 = torch.linalg.solve_triangular(L, torch.eye(H, device=dev, dtype=torch.float64), upper=False)
    lam, Q = torch.linalg.eigh(Q0 @ rf.S.double() @ Q0.T); P = Q0.T @ Q; beta = s * 0.63 / fl["ref"]; rt = ((rf.c[t] + 1) / (rf.n[t] + 2)).clamp(0.02, 3).double(); y = -(fl["d"][fl["look"][t]].double() @ M.T) @ P
    return t, ((y / (1 + rt[:, None] / (2 * beta) * lam[None].clamp_min(0))) @ P.T).float()
COEF = json.loads('''{"0.n1.L":0.223,"0.n2.L":-0.158,"0.o.inL":0.6,"0.down.inL":0.573,"1.n1.L":0.91,"1.n2.L":0.247,"1.o.inL":0.22,"1.down.inL":0.52,"2.n1.L":0.19,"2.n2.L":-0.065,"2.o.inL":0.314,"2.down.inL":0.403,"3.n1.L":0.465,"3.n2.L":-0.046,"3.o.inL":0.076,"3.down.inL":0.434,"4.n1.L":0.309,"4.n2.L":-0.336,"4.o.inL":0.283,"4.down.inL":0.428,"5.n1.L":0.061,"5.n2.L":0.204,"5.o.inL":-0.246,"5.down.inL":0.764,"6.n1.L":0.276,"6.n2.L":-0.093,"6.o.inL":0.196,"6.down.inL":0.018,"7.n1.L":-0.028,"7.n2.L":-0.396,"7.o.inL":-0.271,"7.down.inL":0.294,"8.n1.L":0.059,"8.n2.L":0.144,"8.o.inL":-0.312,"8.down.inL":-0.013,"9.n1.L":-0.165,"9.n2.L":-0.072,"9.o.inL":-0.348,"9.down.inL":0.538,"10.n1.L":0.012,"10.n2.L":-0.296,"10.o.inL":-0.176,"10.down.inL":-0.132,"11.n1.L":-0.388,"11.n2.L":0.274,"11.o.inL":-0.416,"11.down.inL":0.078,"12.n1.L":0.133,"12.n2.L":0.036,"12.o.inL":0.202,"12.down.inL":0.416,"13.n1.L":-0.074,"13.n2.L":0.105,"13.o.inL":-0.247,"13.down.inL":0.137,"14.n1.L":-0.09,"14.n2.L":0.002,"14.o.inL":-0.156,"14.down.inL":-0.092,"15.n1.L":-0.288,"15.n2.L":-0.079,"15.o.inL":0.278,"15.down.inL":0.215,"16.n1.L":0.068,"16.n2.L":0.141,"16.o.inL":0.132,"16.down.inL":0.225,"17.n1.L":0.02,"17.n2.L":-0.088,"17.o.inL":0.211,"17.down.inL":0.34,"18.n1.L":0.235,"18.n2.L":-0.328,"18.o.inL":0.413,"18.down.inL":0.323,"19.n1.L":0.016,"19.n2.L":-0.208,"19.o.inL":-0.037,"19.down.inL":0.201,"20.n1.L":-0.333,"20.n2.L":-0.075,"20.o.inL":0.246,"20.down.inL":0.174,"21.n1.L":-0.135,"21.n2.L":-0.485,"21.o.inL":0.15,"21.down.inL":0.23,"22.n1.L":0.178,"22.n2.L":-0.249,"22.o.inL":-0.022,"22.down.inL":0.098,"23.n1.L":-0.024,"23.n2.L":0.128,"23.o.inL":-0.004,"23.down.inL":-0.161,"0.o.P":-0.34,"0.o.U":0.121,"0.down.P":0.253,"0.down.U":-0.035,"0.gate.U":0.134,"0.z.U":0.179,"1.o.P":-0.13,"1.o.U":-0.462,"1.down.P":-0.392,"1.down.U":-0.252,"1.gate.U":0.072,"1.z.U":0.266,"2.o.P":0.113,"2.o.U":-0.301,"2.down.P":-0.139,"2.down.U":-0.084,"2.gate.U":0.401,"2.z.U":0.491,"3.o.P":-0.161,"3.o.U":-0.106}''')

def edit(ws):
    cpu = ws.dev.type == "cpu"; L = 64 if cpu else 512; m = ws.model; g = ws.gold; dev = ws.dev; To = orig_table(m).to(dev); was = torch.nonzero((m.head != To).any(1))[:, 0]
    docs = [1, 2, 3, 6] if cpu else pick(ws, 56, L, 11, lambda i: i % 4 != 0); D = [d for d in make_dirs(ws, docs[:32], L) if d["name"] in COEF]; par = Params(ws); par.set(D, [0.85 * COEF[d["name"]] for d in D]); tick(f"trunk directions applied: {len(D)}"); del D
    if not cpu: torch.cuda.empty_cache()
    B = [4, 6] if cpu else list(range(0, 400, 4)); A = [1, 2, 3, 0] if cpu else [i for i in range(400) if i % 4]; cap = 48 if cpu else 8192; common = np.arange(300 if cpu else 40000)
    rf = RowFit(ws, A + B, cap, 100 if cpu else 3500, To); nA = sum(len(g.scored(i, 0, min(g.ntok(i), cap))[0]) for i in A); idA = rf.ids[:len(A)]
    if not cpu: torch.cuda.empty_cache(); print(f"card memory in use {torch.cuda.memory_allocated()/2**30:.1f} GiB")
    full = (rf.N, rf.S, rf.n); rf.N = nA; rf.S = (gram(rf.h[:nA]) / nA).float(); rf.n = torch.bincount(torch.from_numpy(np.concatenate(idA)), minlength=rf.V).to(dev).float()
    def fitted(fl, t, r, s, base=To): d = fl["d"][fl["look"][rf.R].clamp_min(0)] * (fl["look"][rf.R] >= 0)[:, None]; return rf.solve(t, r, (s * 0.63 / fl["ref"], d, fl["Mp"]), newton=1)
    def tab(D): W = To.clone(); W[rf.R] = (rf.W + D).to(BF); return W
    fl = first_layer(ws, To, [t[:1024] for t in idA], common); ev = Ev(ws, B, 48 if cpu else 1536); b, Hb = ev(To, name="held, trunk edit only (start scales + original rows read 0.19589 here)"); best = None
    for t, r in ((3e-2, 30), (1.2e-2, 10)):
        D = fitted(fl, t, r, 1.0); x = ev.head(Hb, tab(D)); v = x[0].sum() / x[1].sum(); ev.show(f"held, head only, t {t:g} shared {r}", x, b); best = (v, t, r, D.cpu()) if best is None or v < best[0] else best
    _, t, r, D = best; W = tab(D.to(dev)); tt, Dt = tail_rows(rf, fl, 0.3, rf.R); W[tt] = (To[tt].float() + Dt).to(BF); ev(W, None, f"held, rows tied incl. {len(tt)} other rows", b); del W, Dt, D, Hb
    rf.N, rf.S, rf.n = full; fl = first_layer(ws, To, [t[:1024] for t in rf.ids], common); D = fitted(fl, t, r, 1.0); W = tab(D); tt, Dt = tail_rows(rf, fl, 0.3, rf.R); W[tt] = (To[tt].float() + Dt).to(BF)
    ix = torch.unique(torch.cat([rf.R, tt, was])); ws.set_embedding_rows(ix.cpu(), W[ix].float().cpu()); tick(f"final rows from all documents: {len(ix)}")
    del rf, fl, W, To, ev
    if not cpu: torch.cuda.empty_cache()
