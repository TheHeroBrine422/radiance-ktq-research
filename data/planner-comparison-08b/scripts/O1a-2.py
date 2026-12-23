import math, time
import numpy as np
import torch
from ktqar.wsp import fwsp, ops, batch
BF = torch.bfloat16
T0 = time.time()
def say(*a): print(f"[{time.time()-T0:6.1f}]", *a, flush=True)

def head_quads(ws, h, r, K=32, seed=0):
    """per scored row: G = E^T (q - p) (the KL's slope w.r.t. the final hidden state) and A [K,H]: sampled centred token rows, A^T A ~ E^T (diag q - q q^T) E"""
    m = ws.model; g = ws.gold; dev = h.device; E = m.head
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    tid, tlp, pt = g.targets(r, dev); Gs, As, kls = [], [], []
    for c in range(0, len(h), 512):
        z = m.logits(h[c:c+512].to(BF)); lq = torch.log_softmax(z, -1); q = lq.exp(); t, lp, tail = tid[c:c+512], tlp[c:c+512], pt[c:c+512].clamp_min(0)
        p = lp.exp(); qh = q.gather(1, t); qt = (1 - qh.sum(1)).clamp_min(1e-6)
        d = q * (1 - tail / qt)[:, None]; d.scatter_(1, t, qh - p)
        G = (d.to(BF) @ E).float(); mu = (q.to(BF) @ E).float()
        cdf = q.double().cumsum(1); u = torch.rand(len(q), K, device=dev, generator=gen, dtype=torch.float64) * cdf[:, -1:]
        v = torch.searchsorted(cdf, u).clamp_max(E.shape[0]-1)
        As.append(((E[v].float() - mu[:, None]) / math.sqrt(K)).to(BF)); Gs.append(G)
        kls.append((p * (lp - lq.gather(1, t))).sum(1) + torch.where(tail > 0, tail * (tail.clamp_min(1e-30).log() - qt.log()), torch.zeros_like(tail)))
    return torch.cat(Gs), torch.cat(As), torch.cat(kls)

class Win:
    """unpadded windows [0, T) of fit documents, the student's states at every layer (for forward differences that start at layer l)"""
    def __init__(self, ws, docs, T, K=32, B=None):
        self.ws, m, g = ws, ws.model, ws.gold
        if ws.dev.type == 'cpu': T, B = 128, 2
        self.T = T; self.B = B or 8192 // T
        self.docs = [d for d in docs if g.ntok(d) >= T and len(g.scored(d, 0, T)[0]) >= 32][:4 if ws.dev.type == 'cpu' else None]
        self.docs = self.docs[:len(self.docs) // self.B * self.B] or self.docs[:self.B]
        self.sel, rows, dd = [], [], []
        for a, d in enumerate(self.docs):
            j, r = g.scored(d, 0, T); self.sel.append(torch.from_numpy(a % self.B * T + j)); rows.append(r); dd.append(np.full(len(j), a))
        self.rowdoc = torch.from_numpy(np.concatenate(dd)).to(ws.dev)
        self.batches = [list(range(c, min(c + self.B, len(self.docs)))) for c in range(0, len(self.docs), self.B)]
        self.bs = [torch.cat([self.sel[a] for a in b]).to(ws.dev) for b in self.batches]
        self.x0 = [torch.cat([m.embed(g.ids(self.docs[a], 0, T)) for a in b]) for b in self.batches]
        self.rebase(True)
        hb = torch.cat(self.h0); G, A = [], []; self.kl0 = 0.; n = 0
        for i, r in enumerate(rows):
            Gi, Ai, k = head_quads(ws, hb[n:n+len(r)], r, K, i); n += len(r); G.append(Gi); A.append(Ai); self.kl0 += float(k.sum())
        self.G, self.A = torch.cat(G), torch.cat(A); self.kl0 /= n; self.N = n
    def rebase(self, keep=False):
        m = self.ws.model; self.st = []; self.h0 = []
        for x, s in zip(self.x0, self.bs):
            kw = batch.kwargs(m, x, x.device); L = [x]
            for ly in m.layers: x = ly(x, **kw).to(BF); L.append(x)
            self.st.append(L[:-1]); self.raw = L[-1]; self.h0.append(m.fnorm(x).reshape(-1, x.shape[-1])[s].float())
    def run(self, l):
        m = self.ws.model; out = []
        for L, s in zip(self.st, self.bs):
            x = L[l]; kw = batch.kwargs(m, x, x.device)
            for ly in m.layers[l:]: x = ly(x, **kw).to(BF)
            out.append(m.fnorm(x).reshape(-1, x.shape[-1])[s].float())
        return out
    def project(self, hs, step):
        dh = (torch.cat(hs) - torch.cat(self.h0)) / step; J = []
        for c in range(0, len(dh), 2048): J.append(torch.bmm(self.A[c:c+2048].float(), dh[c:c+2048, :, None])[..., 0])
        return (dh * self.G).sum(1), torch.cat(J)            # slope per row, J [rows, K]

def psolve(M, b, ridge):
    M = M.float(); M = M + ridge * M.diagonal().mean() * torch.eye(len(b), device=M.device)
    f, info = torch.linalg.cholesky_ex(M)
    if int(info): return torch.linalg.solve(M.double(), b.double()).float()
    return torch.cholesky_solve(b.float()[:, None], f)[:, 0]

def xty(X, Y, c=16384): return sum(X[i:i+c].T @ Y[i:i+c] for i in range(0, len(X), c))
lg = lambda r, lo=0.7, hi=1.43: r.clamp(lo, hi).log()

def lens(ws, docs, maxtok, K=16):
    """final-state slopes on the fit documents: rows (in the propagator's row order), target move -G*gain/rms in residual units, 1/rms, and the Fisher metric in residual units"""
    m, g = ws.model, ws.gold
    if ws.dev.type == 'cpu': maxtok = 128
    ids = [g.ids(i, 0, min(g.ntok(i), maxtok)) for i in docs]; hs = [m.embed(t)[0].to(BF) for t in ids]
    for l, ly in enumerate(m.layers): hs = batch.run_layer(m, ly, l, hs)[0]
    gain = ws.get_norm_gain(ops.FINAL_NORM).to(ws.dev); ix, R, S, F, off, kl = [], [], [], 0., 0, 0.
    for i, x in zip(docs, hs):
        j, r = g.scored(i, 0, len(x))
        if len(j):
            jj = torch.from_numpy(j).to(ws.dev); x = x[jj]; h = m.fnorm(x[None])[0]; G, A, k = head_quads(ws, h, r, K, i); ir = 1 / x.float().pow(2).mean(1, keepdim=True).sqrt()
            ix.append(jj + off); R.append(-G * gain * ir); S.append(ir); kl += float(k.sum())
            for c in range(0, len(A), 2048): a = (A[c:c+2048].float() * gain).flatten(0, 1); F = F + a.T @ a
        off += len(ids[docs.index(i)])
    ix = torch.cat(ix); say("lens rows", len(ix), "kl", kl / len(ix)); return ix, torch.cat(R), torch.cat(S), F / len(ix)

def bases(ws, docs, maxtok, LN, want, layers=range(24), ridge=1e-2, lridge=0.1):
    """per-layer candidate edits, all measured at the current level (not sequential): {(layer, basis): [(kind, name, log-multiplier or shift)]}"""
    m = ws.model; prop = fwsp.TwinPropagator(ws, docs, maxtok); D = {}; I = torch.eye(1024, device=ws.dev); lix, lR, lS, F0 = LN; F = F0 * (1024 / F0.trace())
    for l in range(m.NL):
        if l > max(layers): break
        if l in layers:
            tp = prop.taps(l); pre = f"{m.L}.{l}."; gdn = m.layer_types[l] == "linear_attention"
            ai = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"] if gdn else ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            ao = "linear_attn.out_proj" if gdn else "self_attn.o_proj"; mi = ["mlp.gate_proj", "mlp.up_proj"]; mo = "mlp.down_proj"
            W = (l / 23) * F + (1 - l / 23) * I
            hs = torch.cat([h.to(ws.dev) for h in prop.hs]).float(); ht = torch.cat([h.to(ws.dev) for h in prop.ht]).float(); res = ht - hs; del hs, ht
            def add(b, *e): D.setdefault((l, b), []).extend(e)
            for nm, subs in (("ai", ai), ("ao", [ao]), ("mi", mi), ("mo", [mo])):
                for s in subs:
                    k = pre + s; t = tp[k]; ys, yt, xs = t.ys, t.yt, t.xs; ns = ys.pow(2).sum(0) + 1e-9
                    if "A" + nm in want: add("A" + nm, ("svh", k, lg((yt.pow(2).sum(0) / ns).sqrt())))
                    if "T" + nm in want: add("T" + nm, ("svh", k, lg((yt * ys).sum(0) / ns)))
                    cb = "Ca" if nm in ("ai", "ao") else "Cm"; wr = nm in ("ao", "mo")
                    if wr: res = res + yt - ys
                    need = cb in want or (wr and "Du" + nm[0] in want)
                    if need: V = ws.effective_weight(k, with_suh=True); XX = xty(xs, xs); VW = V @ W if wr else V; VV = VW @ V.T
                    if cb in want:
                        yl = t.yl; c = ((yl * ys).sum(0) / ns).clamp(0.3, 3); R = yl / c - ys; del yl
                        add(cb, ("suh", k, lg(1 + psolve(XX * VV, (VW * xty(xs, R)).sum(1), ridge)))); del R
                    if wr and "Du" + nm[0] in want: add("Du" + nm[0], ("suh", k, lg(1 + psolve(XX * VV, (VW * xty(xs, res)).sum(1), ridge))))
                    if wr and "Ds" + nm[0] in want: add("Ds" + nm[0], ("svh", k, lg(1 + psolve(xty(ys, ys) * W, (W * xty(ys, res)).sum(1), ridge))))
                    if wr and "U" + nm[0] in want: add("U" + nm[0], ("svh", k, torch.full((ys.shape[1],), 0.05, device=ws.dev)))
                    if wr and "Ls" + nm[0] in want:
                        Y = ys[lix] * lS; add("Ls" + nm[0], ("svh", k, lg(1 + psolve(xty(Y, Y) * F0, (ys[lix] * lR).sum(0), lridge)))); del Y
                    if wr and "Lu" + nm[0] in want:
                        V1 = V if need else ws.effective_weight(k, with_suh=True); X = xs[lix] * lS
                        add("Lu" + nm[0], ("suh", k, lg(1 + psolve(xty(X, X) * (V1 @ F0 @ V1.T), (V1 * xty(xs[lix], lR)).sum(1), lridge)))); del X, V1
                    if need: del V, XX, VW, VV
                    del ys, yt, xs, t
            if gdn and "dt" in want:
                n = f"{m.LP}layers.{l}.linear_attn.dt_bias"; t = tp[pre + "linear_attn.in_proj_a"]
                add("dt", ("dt", n, fwsp._dt_shift(t.ys, t.yt, ws.get_param(n).to(ws.dev)).clamp(-1, 1)))
            if not gdn and "kn" in want: add("kn", ("norm", f"{m.LP}layers.{l}.self_attn.k_norm.weight", torch.full((256,), 0.05, device=ws.dev)))
            del tp, res
        prop.advance(l); torch.cuda.empty_cache() if ws.dev.type == "cuda" else None
    return D

class Edits:
    """apply sums of directions around the entry state"""
    def __init__(self, ws):
        self.ws = ws; self.s0 = {k: tuple(t.clone().float() for t in ws.get_scales(k)) for k in ws.model.qlin}; self.n0 = {}
    def base(self, n):
        if n not in self.n0: self.n0[n] = self.ws.get_param(n) if n.endswith("dt_bias") else self.ws.get_norm_gain(n)
        return self.n0[n]
    def apply(self, dirs, cs, commit=False):
        """set the entry state times exp(sum c * v) on every tensor the directions touch; returns the touched list"""
        acc = {}
        for d, c in zip(dirs, cs):
            for kind, n, v in d: acc[(kind, n)] = acc.get((kind, n), 0) + float(c) * v
        for (kind, n), v in acc.items():
            v = v.cpu()
            if kind in ("suh", "svh"):
                s = self.s0[n][kind == "svh"] * v.exp()
                if commit: self.ws.set_scales(n, **{kind: s})
                else: self.ws.model.set_scales_live(n, **{kind: s})
            elif kind == "dt": self.ws.set_param(n, self.base(n) + v)
            else: self.ws.set_norm_gain(n, self.base(n) * v.exp())

def gn_measure(win, ed, dirs, starts, tmax=1e9):
    gs, Js = [], []; t0 = time.time()
    for a, (d, l) in enumerate(zip(dirs, starts)):
        s = sstep(d) * (1 if a % 2 else -1); ed.apply([d], [s]); hs = win.run(l); ed.apply([d], [0.0])
        g, J = win.project(hs, s); gs.append(g); Js.append(J)
        if a == 4: say(f"  {(time.time()-t0)/5:.2f} s per direction, first starts {starts[:5]}")
        if time.time() - t0 > tmax: say("TIME CUT at", a + 1, "of", len(dirs)); break
    return torch.stack(gs), torch.stack(Js)                  # [P, rows], [P, rows, K]

def grams(win, g, J, folds=4):
    out = []; fd = win.rowdoc % folds
    for f in range(folds):
        use = fd == f; n = int(use.sum()); H = 0.; ix = use.nonzero()[:, 0]
        for c in range(0, n, 4096): Ju = J[:, ix[c:c+4096]].flatten(1).float(); H = H + (Ju @ Ju.T).double()
        out.append((g[:, use].double().sum(1), H, n))
    return out

def gsolve(g, H, lam, floor=1e-5):
    lam = lam if torch.is_tensor(lam) else torch.full_like(g, lam)
    return torch.linalg.solve(H + torch.diag(lam * H.diagonal() + floor), -g)

def gcv(parts, ix=None, lams=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0), floor=1e-5):
    """doc-wise cross-validated quadratic gain per ridge"""
    if ix is not None: parts = [(g[ix], H[ix][:, ix], n) for g, H, n in parts]
    tot = sum(p[2] for p in parts); G = sum(p[0] for p in parts); HH = sum(p[1] for p in parts); out = []
    for lam in lams:
        v = 0.
        for gf, Hf, n in parts:
            c = gsolve((G - gf) / (tot - n), (HH - Hf) / (tot - n), lam, floor); v += float(gf @ c + 0.5 * c @ Hf @ c) / tot
        out.append((lam, round(v, 6)))
    return min(out, key=lambda t: t[1]), out, G / tot, HH / tot

def sstep(d): return min(2.0, 0.06 / (float(torch.cat([e[2] for e in d]).pow(2).mean().sqrt()) + 1e-6))

def gn_measure(win, ed, dirs, starts, tmax=1e9):
    """forward differences; the base for a start layer l is the mean of re-runs from l with a 0.2 % jitter, so its bf16 rounding noise is independent of the slope G"""
    gs, Js = [], []; t0 = time.time(); m = win.ws.model; base = {}; main = win.h0
    for a, (d, l) in enumerate(zip(dirs, starts)):
        if l not in base:
            acc = None; J0 = []
            for e in (0.002, -0.002, 0.001):
                jd = [("svh", f"{m.L}.{l}.mlp.down_proj", torch.full((1024,), e, device=win.ws.dev))]
                ed.apply([jd], [1.0]); hs = win.run(l); ed.apply([jd], [0.0]); acc = hs if acc is None else [x + y for x, y in zip(acc, hs)]
            base[l] = [x / 3 for x in acc]; dn = torch.cat(base[l]) - torch.cat(main); print(f"  start {l}: base noise . slope {float((dn * win.G).sum(1).mean()):+.6f}")
        s = sstep(d) * (1 if a % 2 else -1); ed.apply([d], [s]); hs = win.run(l); ed.apply([d], [0.0])
        win.h0 = base[l]; g, J = win.project(hs, s); win.h0 = main; gs.append(g); Js.append(J)
        if a == 20: say(f"  {(time.time()-t0)/21:.2f} s per direction")
        if time.time() - t0 > tmax: say("TIME CUT at", a + 1, "of", len(dirs)); break
    return torch.stack(gs), torch.stack(Js)

def bases2(ws, docs, maxtok, LN, layers=range(24), ridge=1e-2):
    m = ws.model; prop = fwsp.TwinPropagator(ws, docs, maxtok); D = {}; I = torch.eye(1024, device=ws.dev); F0 = LN[3]; F = F0 * (1024 / F0.trace())
    cor = lambda a, b: (lambda v: v - v.mean())(((a * b).sum(0) / (a.pow(2).sum(0) * b.pow(2).sum(0)).sqrt().clamp_min(1e-9)).clamp(0.2, 1).log())
    rat = lambda t, s: lg((t.pow(2).sum(0) / (s.pow(2).sum(0) + 1e-9)).sqrt())
    for l in range(m.NL):
        tp = prop.taps(l); pre = f"{m.L}.{l}."; gdn = m.layer_types[l] == "linear_attention"
        W = (l / 23) * F + (1 - l / 23) * I
        res = torch.cat([h.to(ws.dev) for h in prop.ht]).float() - torch.cat([h.to(ws.dev) for h in prop.hs]).float()
        def add(b, kind, k, v): D.setdefault((l, b), []).append((kind, k, v))
        if gdn: rd = [("linear_attn.in_proj_qkv", None), ("linear_attn.in_proj_z", "z")]; ao = "linear_attn.out_proj"
        else: rd = [("self_attn.q_proj", "qk"), ("self_attn.k_proj", "qk"), ("self_attn.v_proj", "v")]; ao = "self_attn.o_proj"
        for s, tag in rd + [("mlp.gate_proj", "gate"), ("mlp.up_proj", "up")]:
            k = pre + s; t = tp[k]; ys, yt = t.ys, t.yt; A = rat(yt, ys); C = cor(yt, ys)
            if tag is None:
                mk = torch.zeros_like(A); mk[:4096] = 1
                for tg, q in (("qk", mk), ("v", 1 - mk)): add("A" + tg, "svh", k, A * q); add("N" + tg, "svh", k, C * q)
            else: add("A" + tag, "svh", k, A); add("N" + tag, "svh", k, C)
            del ys, yt
            if s in ("linear_attn.in_proj_qkv", "self_attn.q_proj", "mlp.gate_proj"):
                n = f"{m.LP}layers.{l}." + ("post_attention_layernorm" if "gate" in s else "input_layernorm") + ".weight"; xs, xt = t.xs, t.xt; w = "m" if "gate" in s else "a"
                add("An" + w, "norm", n, rat(xt, xs)); add("Nn" + w, "norm", n, cor(xt, xs)); del xs, xt
        for s, w in ((ao, "a"), ("mlp.down_proj", "m")):
            k = pre + s; t = tp[k]; ys, yt, xs = t.ys, t.yt, t.xs; res = res + yt - ys; add("Ao" + w, "svh", k, rat(yt, ys))
            V = ws.effective_weight(k, with_suh=True); VW = V @ W
            add("Du" + w, "suh", k, lg(1 + psolve(xty(xs, xs) * (VW @ V.T), (VW * xty(xs, res)).sum(1), ridge))); del V, VW
            add("Ds" + w, "svh", k, lg(1 + psolve(xty(ys, ys) * W, (W * xty(ys, res)).sum(1), ridge))); del ys, yt
            xt = t.xt; add("Ax" + w, "suh", k, rat(xt, xs)); add("Nx" + w, "suh", k, cor(xt, xs)); del xs, xt, t
        del tp, res
        prop.advance(l); torch.cuda.empty_cache() if ws.dev.type == "cuda" else None
    return D

def tune(parts, types, rounds=2):
    """ridge per basis type, coordinate descent on the document-wise cross-validated gain (on the CPU); a small margin before a type's ridge moves"""
    P = [(g.cpu(), H.cpu(), n) for g, H, n in parts]; tot = sum(p[2] for p in P); G = sum(p[0] for p in P); HH = sum(p[1] for p in P); u = sorted(set(types)); ti = torch.tensor([u.index(t) for t in types])
    def cv(lam):
        v = 0.
        for gf, Hf, n in P: c = gsolve((G - gf) / (tot - n), (HH - Hf) / (tot - n), lam[ti]); v += float(gf @ c + .5 * c @ Hf @ c) / tot
        return v
    best = min(((cv(torch.full((len(u),), x, dtype=torch.float64)), x) for x in (.01, .03, .1, .3, 1., 3.))); lam = torch.full((len(u),), best[1], dtype=torch.float64); v0 = v = best[0]
    for _ in range(rounds):
        for i in range(len(u)):
            for f in (0.03, 0.3, 3., 30., 1e4):
                l2 = lam.clone(); l2[i] = best[1] * f; w = cv(l2)
                if w < v - 5e-6: v, lam = w, l2
    c = gsolve(G / tot, HH / tot, lam[ti]); print("ridge", {k: round(float(x), 4) for k, x in zip(u, lam)}); return c, v0, v, G / tot, HH / tot

def fnorm_fit(ws, docs, maxtok, held, ridges=(0.3, 1.0, 3.0), K=16):
    """Gauss-Newton step for the final norm's gain on cached final states: dz = (h * d) E^T; read on `held` documents from their states"""
    g = ws.gold; m = ws.model; H = 0.; b = 0.; N = 0
    ids = lambda ds: [g.ids(i, 0, min(g.ntok(i), maxtok)) for i in ds]
    for i, h in zip(docs, batch.final_hidden(m, ids(docs))):
        j, r = g.scored(i, 0, len(h))
        if not len(j): continue
        h = h[torch.from_numpy(j).to(h.device)].float(); G, A, _ = head_quads(ws, h, r, K, i); b = b + (h * G).sum(0).double(); N += len(j)
        for c in range(0, len(h), 1024): a = (A[c:c+1024].float() * h[c:c+1024, None]).flatten(0, 1); H = H + (a.T @ a).double()
    b, H = b / N, H / N; out = {}
    HH = [(i, h) for i, h in zip(held, batch.final_hidden(m, ids(held)))]
    def read(mult):
        t, n = 0., 0
        for i, h in HH:
            j, r = g.scored(i, 0, len(h))
            if not len(j): continue
            h = (h[torch.from_numpy(j).to(h.device)].float() * mult).to(BF); tid, tlp, pt = g.targets(r, h.device)
            t += sum(float(fwsp.klmod.chunk_kl(h[c:c+1024], m.head, tid[c:c+1024], tlp[c:c+1024], pt[c:c+1024])) for c in range(0, len(j), 1024)); n += len(j)
        return t / n
    k0 = read(torch.ones(H.shape[0], device=H.device)); best = (k0, None)
    for lam in ridges:
        d = torch.linalg.solve(H + lam * torch.diag(H.diagonal()) + 1e-4 * H.diagonal().mean() * torch.eye(len(b), device=H.device), -b)
        mult = (1 + d).clamp(0.6, 1.6).float(); k = read(mult); say(f"  final norm lam {lam}: rows {N} predicted {float(b @ d + .5 * d @ H @ d):+.5f} held {k0:.5f} -> {k:.5f} ({k/k0-1:+.2%}) |d| {float(d.abs().mean()):.4f}")
        if k < best[0]: best = (k, mult)
    return best[1]
ZONE, WD, FD, NB = 4, (0, 4, 6), (1, 2, 5, 7), 3
def edit(ws):
    m = ws.model; held = [i for i in range(400) if i % 8 == 3]; cpu = ws.dev.type == "cpu"
    read = lambda: ws.kl(held, 768)["kl"]; k0 = read(); say("held kl", k0)
    rng = np.random.default_rng(1); pick = lambda s: [int(i) for i in rng.permutation([i for i in range(400) if i % 8 in s])]
    fit = sorted(pick(FD)[:56]) if not cpu else [0, 1]
    LN = lens(ws, fit[::2] if not cpu else fit, 900); D = bases2(ws, fit, 900, LN); say("bases", len(D)); del LN
    if not cpu: torch.cuda.empty_cache()
    g_ = ws.gold; wd = [d for d in pick(WD) if g_.ntok(d) >= 512 and len(g_.scored(d, 0, 512)[0]) >= 32][:16 * NB] if not cpu else [0, 1, 2, 3, 4, 5, 6, 7]
    win = Win(ws, wd, 512); say("win", len(win.docs), win.N, win.kl0)
    ty = sorted({b for _, b in D}); names, types, dirs, starts = [], [], [], []
    for z in range(0, 24, ZONE):
        for b in ty:
            ls = [l for l in range(z, z + ZONE) if (l, b) in D]; names.append(f"{b}.{z}"); types.append(b); dirs.append([e for l in ls for e in D[(l, b)]]); starts.append(ls[0])
    if cpu: names, types, dirs, starts = names[-24:], types[-24:], dirs[-24:], starts[-24:]
    ed = Edits(ws); g, J = gn_measure(win, ed, dirs, starts, tmax=230); P = len(g); names, types, dirs = names[:P], types[:P], dirs[:P]
    parts = grams(win, g, J, 4 if cpu else 6); del J; c, v0, v, G, H = tune(parts, types); say(f"cv one ridge {v0:+.5f}, per type {v:+.5f}, of {win.kl0:.5f}")
    pc = [(p[0].cpu(), p[1].cpu(), p[2]) for p in parts]
    for t in ty: ix = torch.tensor([a for a, q in enumerate(types) if q == t]); print("only", t, gcv(pc, ix)[0], "c", " ".join(f"{float(c[a]):+.2f}" for a in ix), "| c*", " ".join(f"{float(-G[a]/H[a,a]):+.2f}" for a in ix), "| H", " ".join(f"{float(H[a,a]):.4f}" for a in ix))
    del win; best = (k0, 0.)
    for s in (1.0, 1.4):
        ed.apply(dirs, [s * float(x) for x in c]); k = read(); say(f"held x{s}: {k:.5f} ({k/k0-1:+.2%})"); best = min(best, (k, s))
    ed.apply(dirs, [best[1] * float(x) for x in c], commit=True); say("kept", best)
    mult = fnorm_fit(ws, sorted(pick((0, 1, 2, 4, 5, 6, 7)))[:160] if not cpu else [0, 1], 640 if not cpu else 128, held if not cpu else [3])
    if mult is not None: ws.scale_norm(ops.FINAL_NORM, mult.cpu())
    k = read(); say(f"final held {k:.5f} ({k/k0-1:+.2%})")
