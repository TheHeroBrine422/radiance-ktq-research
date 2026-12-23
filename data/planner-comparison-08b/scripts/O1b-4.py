import torch, time, json, math, numpy as np
from ktqar.wsp import fwsp, ops
from ktqar.wsp.batch import kwargs, BF
T0 = time.time()
def tick(s): print(f"[{time.time()-T0:6.1f}s] {s}", flush=True)

def pick_docs(ws, n, L, mod_excl=4, seed=0):
    g = ws.gold; ok = []
    for i in range(len(g.docs)):
        if mod_excl and i % mod_excl == 0: continue
        if g.ntok(i) >= L and len(g.scored(i, 0, L)[0]) >= L // 8: ok.append(i)
    rng = np.random.default_rng(seed); rng.shuffle(ok); return sorted(ok[:n])

class FD:
    """fixed token block: forward passes from any layer to restricted-vocabulary logits, for measured (finite-change) logit responses"""
    def __init__(s, ws, docs, L, K=64, maxrows=20000, per=8192):
        s.ws, s.m, s.docs, s.L = ws, ws.model, docs, L; m = s.m; g = ws.gold; dev = m.devs[-1]; s.dev = dev
        s.B = max(1, per // L); H = [m.embed(g.ids(i, 0, L))[0].to(BF) for i in docs]
        s.h0 = [torch.stack(H[c:c + s.B]) for c in range(0, len(H), s.B)]
        sel, rows, dd = [], [], []
        for a, i in enumerate(docs):
            j, r = g.scored(i, 0, L - 1); sel.append(a * L + j); rows.append((i, j, r)); dd.append(np.full(len(j), a))
        sel = np.concatenate(sel); dd = np.concatenate(dd); T = [g.targets(r, dev) for _, _, r in rows]
        tid, tlp, pt = (torch.cat([t[q] for t in T]) for q in range(3))
        if len(sel) > maxrows:
            k = np.sort(np.random.default_rng(1).permutation(len(sel))[:maxrows]); sel, dd = sel[k], dd[k]; k = torch.from_numpy(k).to(dev); tid, tlp = tid[k], tlp[k]
        s.sel, s.dd = torch.from_numpy(sel).to(dev), torch.from_numpy(dd).to(dev)
        s.U = torch.unique(tid[:, :K]); s.W = m.head[s.U]; s.ti = torch.searchsorted(s.U, tid[:, :K]); p = tlp[:, :K].exp()
        s.pt = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); s.K = K
        s.n = len(s.sel); tick(f"FD block: {len(docs)} docs x {L}, {s.n} rows, restricted vocabulary {len(s.U)}")
    def layer(s, l, xs):
        m = s.m; return [m.layers[l](x, **kwargs(m, x, s.dev)) for x in xs]
    def cache(s):
        s.h = [s.h0]
        for l in range(s.m.NL): s.h.append(s.layer(l, s.h[-1]))
        s.lq0 = s.head(s.h[-1]); s.kl0 = s.kl(s.lq0)
    def head(s, xs):
        h = torch.cat([s.m.fnorm(x).reshape(-1, x.shape[-1]) for x in xs])[s.sel]; out = []
        for c in range(0, len(h), 4096):
            z = (h[c:c + 4096] @ s.W.T).float(); z = z - torch.logsumexp(z, -1, keepdim=True); q = z.gather(1, s.ti[c:c + 4096])
            out.append(torch.cat([q, torch.log((1 - q.exp().sum(1, keepdim=True)).clamp_min(1e-6))], 1))
        return torch.cat(out)
    def kl(s, lq): return (s.pt * (s.pt.log().clamp_min(-30) - lq)).sum(1)
    def run(s, l, xs=None):
        xs = s.h[l] if xs is None else xs
        for j in range(l, s.m.NL): xs = s.layer(j, xs)
        return s.head(xs)

def base_state(ws):
    return {k: ws.get_scales(k) for k in ws.keys}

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

def make_dirs(ws, docs, L):
    """measured moment / least-squares patterns against the original model's activations, one direction per tensor and pattern"""
    m = ws.model; prop = fwsp.TwinPropagator(ws, docs, L); D = []
    rms = lambda t: t.pow(2).mean(0).sqrt().clamp_min(1e-9)
    cl = lambda v: v.nan_to_num(0).clamp(-0.5, 0.5).cpu()
    for l in range(m.NL):
        taps = prop.taps(l); P = f"{m.L}.{l}."; at = m.layer_types[l] != "linear_attention"
        def add(tier, nm, items, step=1.0): D.append(dict(name=f"{l}.{nm}", l=l, tier=tier, items=items, step=step))
        def g_out(s): t = taps[P + s]; return cl((rms(t.yt) / rms(t.ys)).log())
        def g_ls(s): t = taps[P + s]; ys = t.ys; return cl(((t.yt * ys).sum(0) / ys.pow(2).sum(0).clamp_min(1e-9)).clamp(0.3, 2).log())
        def g_in(s): t = taps[P + s]; return cl((rms(t.xt) / rms(t.xs)).log())
        n = lambda s, side: len(ws.get_scales(P + s)[0 if side == "suh" else 1])
        U = lambda s, v=0.05, side="svh": torch.full((n(s, side),), v)
        o = "self_attn.o_proj" if at else "linear_attn.out_proj"; dn = "mlp.down_proj"; g = "mlp.gate_proj"; u = "mlp.up_proj"
        for w, a in ((o, "o"), (dn, "down")):
            add(1, a + ".U", [(P + w, "svh", U(w))]); add(1, a + ".P", [(P + w, "svh", g_out(w))]); add(1, a + ".L", [(P + w, "svh", g_ls(w))]); add(2, a + ".in", [(P + w, "suh", g_in(w))])
        add(1, "gate.U", [(P + g, "svh", U(g))]); add(2, "gate.P", [(P + g, "svh", g_out(g))]); add(2, "up.P", [(P + u, "svh", g_out(u))])
        v = g_in(g); add(2, "mlp.in", [(P + g, "suh", v), (P + u, "suh", v)])
        if at:
            rd = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            nm = f"{m.LP}layers.{l}.self_attn.q_norm.weight"; add(1, "q.temp", [(nm, "norm", torch.full((256,), 0.05))])
            add(2, "q.P", [(P + rd[0], "svh", g_out(rd[0]))]); add(2, "v.P", [(P + rd[2], "svh", g_out(rd[2]))])
        else:
            rd = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
            add(1, "z.U", [(P + rd[1], "svh", U(rd[1]))]); add(2, "z.P", [(P + rd[1], "svh", g_out(rd[1]))]); add(2, "qkv.P", [(P + rd[0], "svh", g_out(rd[0]))])
            nm = f"{m.LP}layers.{l}.linear_attn.dt_bias"; add(1, "dt.U", [(nm, "dt", torch.full((16,), 0.1))])
            t = taps[P + "linear_attn.in_proj_a"]; dt = ws.get_param(nm).to(ws.dev); add(2, "dt.P", [(nm, "dt", fwsp._dt_shift(t.ys, t.yt, dt).clamp(-1, 1).cpu())])
        v = g_in(rd[0]); add(2, "mix.in", [(P + r, "suh", v) for r in rd])
        del taps; prop.advance(l)
    print("drift", " ".join(f"{x:.3f}" for x in prop.drift)); return D

def measure(fd, par, D, limit):
    """finite-change responses: J[d] = (log q after the direction's step - log q) / step"""
    J, dk, done = [], [], []; t = time.time()
    for i, d in enumerate(D):
        if time.time() - t > limit: tick(f"stopped at direction {i} of {len(D)}"); break
        par.live(d["items"], d["step"]); lq = fd.run(d["l"]); par.live(d["items"], 0.0)
        J.append(((lq - fd.lq0) / d["step"]).half()); dk.append((fd.kl(lq) - fd.kl0) / d["step"]); done.append(d)
    tick(f"{len(done)} directions, {(time.time()-t)/max(len(done),1):.3f} s each"); return J, torch.stack(dk), done

def normal(fd, J, dk, D, mask):
    """per-row mean curvature (Fisher metric at the student) and slope of the KL in the directions' coordinates"""
    r = torch.nonzero(mask)[:, 0]; w = (0.5 * (fd.lq0[r].exp() + fd.pt[r])).sqrt(); N = len(r); n = len(J)
    A = torch.empty(n, len(r) * (fd.K + 1), dtype=torch.half, device=w.device)
    for i, j in enumerate(J): A[i] = ((j[r].float()) * w).reshape(-1).half()
    H = torch.zeros(n, n, dtype=torch.float64, device=w.device)
    for c in range(0, A.shape[1], 1 << 18): a = A[:, c:c + (1 << 18)].float(); H += (a @ a.T).double()
    H /= N; g = dk[:, r].double().mean(1); st = torch.tensor([d["step"] for d in D], dtype=torch.float64, device=w.device)
    return H, g - 0.5 * st * H.diagonal(), N

def solve(H, g, lam):
    s = H.diagonal().clamp_min(1e-12).sqrt(); C = H / s[:, None] / s[None]
    return -torch.linalg.solve(C + lam * torch.eye(len(s), dtype=H.dtype, device=H.device), g / s) / s
def quad(H, g, a): return float(g @ a + 0.5 * a @ H @ a)
import torch.nn.functional as F
from ktquant_vjp.loss import chunk_kl
from ktqar.wsp.batch import run_layer
class Tail:
    """states of the last MLP, the final norm and the head on many scored rows; closed-form fits of the parts that enter (nearly) linearly there"""
    def __init__(s, ws, docs, maxtok, cap):
        s.ws = ws; m = s.m = ws.model; g = ws.gold; dev = s.dev = m.devs[-1]; s.l = m.NL - 1; s.P = f"{m.L}.{s.l}.mlp."
        n = [min(g.ntok(i), maxtok) for i in docs]; hs = [m.embed(g.ids(i, 0, k))[0].to(BF) for i, k in zip(docs, n)]
        for l in range(s.l): hs = run_layer(m, m.layers[l], l, hs)[0]
        subs = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        if hs[0].is_cuda: torch.cuda.empty_cache()
        rw = [g.scored(i, 0, k) for i, k in zip(docs, n)]; cn = np.cumsum([0] + [len(j) for j, _ in rw]); tot = int(cn[-1]); k = np.sort(np.random.default_rng(3).permutation(tot)[:cap]); acc = [[] for _ in range(4)]; tt = [[] for _ in range(3)]; dd = []
        for c in range(0, len(docs), 40):
            z = range(c, min(c + 40, len(docs))); out, rec = run_layer(m, m.layers[s.l], s.l, [hs[a] for a in z], subs); off = 0; pick = []
            for a in z:
                j, r = rw[a]; q = k[(k >= cn[a]) & (k < cn[a + 1])] - cn[a]
                if len(q): pick.append(off + j[q]); dd.append(np.full(len(q), docs[a])); [u.append(v[torch.from_numpy(q)]) for u, v in zip(tt, g.targets(r, "cpu"))]
                off += n[a]
            if pick:
                ix = torch.from_numpy(np.concatenate(pick)).to(dev)
                for u, v in zip(acc, [rec[q][1] for q in subs] + [torch.cat(out)]): u.append(v.to(dev)[ix])
            del rec, out
            for a in z: hs[a] = None
        s.N = len(k); s.doc = np.concatenate(dd); s.tid, s.tlp, s.pt = (torch.cat(t).to(dev) for t in tt); s.g, s.u, s.d, s.x = (torch.cat(t) for t in acc); del acc, hs; s.mid = (s.x.float() - s.d.float()).to(BF)
        if dev.type == "cuda": torch.cuda.empty_cache(); print(f"card memory in use {torch.cuda.memory_allocated()/2**30:.1f} GiB")
        s.V = ws.effective_weight(s.P + "down_proj", with_suh=True).float(); s.fn = f"{m.LP}norm.weight"; s.G = ws.get_norm_gain(s.fn).to(dev); s.W = m.head
        s.par = {k: torch.zeros(q, device=dev) for k, q in (("fin", len(s.G)), ("svh", len(s.G)), ("up", s.g.shape[1]), ("gate", s.g.shape[1]))}
        tick(f"tail states: {sum(n)} tokens, {tot} scored, {s.N} kept")
    def state(s, r, par=None):
        p = par or s.par; g = s.g[r].float() * p["gate"].exp(); u = s.u[r].float() * p["up"].exp(); a = F.silu(g) * u
        d = (a @ s.V) * p["svh"].exp(); x = s.mid[r].float() + d; ir = torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6); sg = torch.sigmoid(g)
        q = (g * sg * (1 + g * (1 - sg))) * u; return x, d, a, q, ir, x * ir * s.G * p["fin"].exp()
    def kl(s, r, par=None, W=None):
        out = []
        for c in r.split(1024 if s.V.is_cuda else 128): out.append(chunk_kl(s.state(c, par)[-1].to(BF), s.W if W is None else W, s.tid[c], s.tlp[c], s.pt[c], per_row=True).double())
        return torch.cat(out)
    def grads(s, r, S=2, K=32):
        """slope and curvature of the KL in the scale vectors (joint, sampled Fisher metric)"""
        dev, W = s.dev, s.W; n1, n2 = len(s.G), s.g.shape[1]; Pn = 2 * n1 + 2 * n2; gen = torch.Generator(dev).manual_seed(0); buf = []
        H = torch.zeros(Pn, Pn, device=dev); b = torch.zeros(Pn, dtype=torch.float64, device=dev)
        def flush():
            A = torch.cat(buf); buf.clear(); H.addmm_(A.T, A)
        for c in r.split(1024 if W.is_cuda else 128):
            x, d, a, q, ir, h = s.state(c); ps = torch.softmax((h.to(BF) @ W.T).float(), -1); tid = s.tid[c]; pt, tail = s.target(c)
            top = ps.gather(1, tid); st = (1 - top.sum(1, keepdim=True)).clamp_min(1e-6); mean = (ps.to(BF) @ W).float()
            D = ps.mul_(1 - tail / st); D.scatter_(1, tid, top - pt); e = (D.to(BF) @ W).float(); del D, ps            # student minus original; the original's tail follows the student's tail shape
            pk = top[:, :K]; Wk = W[tid[:, :K]].float(); tl = (1 - pk.sum(1, keepdim=True)).clamp_min(1e-6); mt = (mean - (pk[..., None] * Wk).sum(1)) / tl
            A = torch.cat([pk.sqrt()[..., None] * (Wk - mean[:, None]), (tl.sqrt() * (mt - mean))[:, None]], 1)
            eps = torch.randint(0, 2, (len(c), S, K + 1), device=dev, generator=gen).float() * 2 - 1; R = torch.cat([torch.einsum("bsk,bkh->sbh", eps, A), e[None]])        # S samples + the slope row
            def resp(v):                                  # v [B, H] on the final hidden state -> responses of every scale coordinate
                f = v * h; w = v * s.G * s.par["fin"].exp() * ir; w = w - x * ((w * x).mean(1, keepdim=True) * ir * ir); y = (w * s.par["svh"].exp()) @ s.V.T
                return torch.cat([f, w * d, y * a, y * q], 1)
            for i in range(S): buf.append(resp(R[i]))
            b += resp(R[S]).double().sum(0)
            if len(buf) >= 8: flush()
        if buf: flush()
        return H.double() / (S * len(r)), b / len(r)
    def target(s, c):
        pt = s.tlp[c].exp(); tail = s.pt[c].clamp_min(0)[:, None]; tot = pt.sum(1, keepdim=True) + tail; return pt / tot, tail / tot
    def rows_prepare(s, r, M):
        """the M token rows with the largest summed |student - original| probability; per row: their logits, the original's probabilities, the log-mass of all other tokens"""
        dev, W, V = s.dev, s.W, s.W.shape[0]; ch = 1024 if W.is_cuda else 128; ab = torch.zeros(V, device=dev); hs = []; R = list(r.split(ch))
        for c in R:
            h = s.state(c)[-1].to(BF); hs.append(h); ps = torch.softmax((h @ W.T).float(), -1); pt, _ = s.target(c); tid = s.tid[c]; ab.index_add_(0, tid.flatten(), (ps.gather(1, tid) - pt).abs().flatten()); del ps
        ix = ab.topk(M).indices.sort().values; N = len(r); q = dict(ix=ix, h=torch.cat(hs), Z=torch.empty(N, M, device=dev), PT=torch.empty(N, M, device=dev, dtype=torch.half), rest=torch.empty(N, 1, device=dev)); o = 0
        for c, hc in zip(R, hs):
            z = (hc @ W.T).float(); z -= torch.logsumexp(z, -1, keepdim=True); tid = s.tid[c]; pt, tail = s.target(c); st = (1 - z.gather(1, tid).exp().sum(1, keepdim=True)).clamp_min(1e-6); e = o + len(c)
            q["PT"][o:e] = (z.exp() * (tail / st)).scatter_(1, tid, pt)[:, ix].half(); q["Z"][o:e] = z[:, ix]; z[:, ix] = float("-inf"); q["rest"][o:e] = torch.logsumexp(z, -1, keepdim=True); o = e; del z
        return q
    def rows_solve(s, q, tau, D, outer=2, inner=12):
        """token rows by iteratively reweighted ridge (softmax regression on the student's own states): Newton steps, each solved by conjugate gradients; D [M, H] = the row changes (warm start)"""
        h, N = q["h"], len(q["h"]); B = [slice(c, min(c + 8192, N)) for c in range(0, N, 8192)]
        if "Q" not in q:
            S = torch.zeros(h.shape[1], h.shape[1], device=h.device)
            for b in B: x = h[b].float(); S.addmm_(x.T, x)
            ev, Q = torch.linalg.eigh((S / N).double()); q["ev"], q["Q"] = ev.float().clamp_min(0), Q.float()
        lam = tau * float(q["ev"][:-8].mean()); P = torch.empty_like(q["PT"]); norm = lambda b, Z: torch.logaddexp(q["rest"][b], torch.logsumexp(Z, -1, keepdim=True))
        for o in range(outer):
            g = lam * D; cv = torch.full((D.shape[0],), 1e-9, device=h.device)
            for b in B: x = h[b].float(); Z = q["Z"][b] + x @ D.T; p = (Z - norm(b, Z)).exp(); P[b] = p.half(); cv += p.sum(0) / N; g = g + ((p - q["PT"][b].float()).T @ x) / N
            def Hv(d):
                out = lam * d
                for b in B: x = h[b].float(); p = P[b].float(); y = x @ d.T; y = p * (y - (p * y).sum(1, keepdim=True)); out = out + (y.T @ x) / N
                return out
            Pi = lambda v: ((v @ q["Q"]) / (cv[:, None] * q["ev"][None] + lam)) @ q["Q"].T
            x_ = torch.zeros_like(D); res = -g; z = Pi(res); p_ = z; rz = (res * z).sum(); r0 = float(rz)
            for i in range(inner):
                Ap = Hv(p_); al = rz / (p_ * Ap).sum(); x_ = x_ + al * p_; res = res - al * Ap; z = Pi(res); n = (res * z).sum()
                if float(n) < 3e-3 * r0: break
                p_ = z + (n / rz) * p_; rz = n
            def f(c):
                E = D + c * x_; v = 0.5 * lam * float(E.pow(2).sum())
                for b in B: Z = q["Z"][b] + h[b].float() @ E.T; v += float(norm(b, Z).sum() - (q["PT"][b].float() * Z).sum()) / N
                return v
            c, f0, f1 = 1.0, f(0.0), f(1.0)
            while f1 > f0 and c > 0.01: c *= 0.4; f1 = f(c)
            D = D + c * x_ if f1 <= f0 else D; print(f"    tau {tau:g} step {c:.2f}: objective {f1-f0:+.5f}, {i+1} CG iterations", flush=True)
        return D
    def zero(s): s.par = {k: torch.zeros_like(v) for k, v in s.par.items()}
    def names(s): n1, n2 = len(s.G), s.g.shape[1]; return dict(fin=slice(0, n1), svh=slice(n1, 2 * n1), up=slice(2 * n1, 2 * n1 + n2), gate=slice(2 * n1 + n2, 2 * n1 + 2 * n2))
    def scale_step(s, H, b, mu, keep=("fin", "svh", "up", "gate")):
        sl = s.names(); ix = torch.cat([torch.arange(sl[k].start, sl[k].stop) for k in keep]).to(s.dev); A = H[ix][:, ix]; A.diagonal().add_(mu)
        v = torch.zeros_like(b); v[ix] = -torch.cholesky_solve(b[ix][:, None], torch.linalg.cholesky(A))[:, 0]; v = v.clamp(-0.4, 0.4).float()
        return {k: s.par[k] + v[sl[k]] for k in sl}
    def commit(s):
        ws = s.ws; p = s.par
        for key, kind, v in (("down_proj", "svh", p["svh"]), ("up_proj", "svh", p["up"]), ("gate_proj", "svh", p["gate"])):
            ws.set_scales(s.P + key, svh=ws.get_scales(s.P + key)[1] * v.exp().cpu())
        ws.set_norm_gain(s.fn, s.G.cpu() * p["fin"].exp().cpu())
def edit(ws):
    cpu = ws.dev.type == "cpu"; dev = ws.dev; T = Tail(ws, list(range(8 if cpu else 400)), 100 if cpu else 384, 240 if cpu else 140000); al = torch.arange(T.N, device=dev)
    H, b = T.grads(al); T.par = T.scale_step(H, b, 1e-1 if cpu else 1.5e-3); del H, b; tick("scale step")
    q = T.rows_prepare(al, 100 if cpu else 2000); T.commit(); del T.g, T.u, T.d, T.x, T.mid; tick("rows prepared")
    w0 = T.W[q["ix"]].float(); D = T.rows_solve(q, 1e-1 if cpu else 8e-3, torch.zeros_like(w0), 1, 9 if time.time() - T0 < 22 else 5)
    ws.set_embedding_rows(q["ix"].cpu(), (w0 + D).cpu()); print(f"rel change median {float((D.norm(dim=1)/w0.norm(dim=1)).median()):.4f}"); tick("done")
