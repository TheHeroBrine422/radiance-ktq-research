import time, math, numpy as np, torch
from ktqar.wsp import fwsp, ops
from ktqar.wsp.batch import final_hidden
T0 = time.time()
def say(*a): print(f"[{time.time()-T0:.0f}s]", *a, flush=True)
EV = list(range(3, 400, 4))
def valid(ws, d):
    d = [i for i in d if i < ws.n_docs()]; return (d if ws.dev.type == 'cuda' else d[:2]) or [0]
def snap(ws):
    return ({k: tuple(t.clone().float() for t in ws.get_scales(k)) for k in ws.keys}, {n: ws.get_norm_gain(n).clone() for n in ws.norm_names()},
            {n: ws.get_param(n).clone() for n in ws.param_names()})
def lerp(ws, a, b, s, keyf=None):
    """live state = a + s (b - a)"""
    f = lambda k: s if keyf is None else keyf(k) * s
    for k in a[0]:
        c = f(k); ws.set_scales(k, *[x.cpu() + c * (y.cpu() - x.cpu()) for x, y in zip(a[0][k], b[0][k])])
    for n in a[1]:
        if not (torch.equal(a[1][n], b[1][n]) and torch.equal(a[1][n], ws.get_norm_gain(n))): ws.set_norm_gain(n, a[1][n] + s * (b[1][n] - a[1][n]))
    for n in a[2]:
        if not (torch.equal(a[2][n], b[2][n]) and torch.equal(a[2][n], ws.get_param(n))): ws.set_param(n, a[2][n] + s * (b[2][n] - a[2][n]))
BASE = {}
def ev(ws, name, docs=None, mt=1000):
    docs = valid(ws, docs or EV); r = ws.kl(docs, mt)["per_doc"]
    k, n = np.array(r["kl_sum"]), np.array(r["rows"]); d = k / n
    BASE.setdefault("d", d); BASE.setdefault("k", k)
    q = d / BASE["d"]
    say(f"{name}: KL {k.sum()/n.sum():.5f} pooled ratio {k.sum()/BASE['k'].sum():.4f} median {np.median(q):.4f} worse {np.mean(q>1):.2f} bestquarter {k[BASE['d']<=np.quantile(BASE['d'],.25)].sum()/BASE['k'][BASE['d']<=np.quantile(BASE['d'],.25)].sum():.4f}")
    return k.sum() / n.sum()
def suh_moment(ws, docs, mt, prior=0.1, suh=True, dt=False, target="teacher_out", skip=()):
    """per group: ridge suh toward the target, then svh by moment alignment; sequential"""
    m = ws.model; prop = fwsp.TwinPropagator(ws, docs, mt)
    for l in range(m.NL):
        taps = prop.taps(l)
        for gi, g in enumerate(fwsp.GROUPS):
            ks = fwsp._keys_in(m, l, None, g)
            if not ks: continue
            if suh:
                for k in ks:
                    t = taps[k]; s0 = ws.get_scales(k)[0].to(ws.dev).float(); xs = t.xs; V = ws.effective_weight(k, with_suh=False)
                    s = fwsp.solve_in_diag(xs, [V], [(torch.arange(len(xs), device=xs.device), 1.0, [t.target(target)])], s0, prior)
                    r = (s / s0); r = torch.where(torch.isfinite(r), r, torch.ones_like(r)).clamp(.5, 2.); ws.set_scales(k, suh=(s0 * r).cpu())
                taps = prop.retap(l, taps)
            for k in ks:
                t = taps[k]; g_ = (t.yt.pow(2).mean(0).sqrt() / t.ys.pow(2).mean(0).sqrt().clamp_min(1e-12)).clamp(.5, 2.)
                ws.set_scales(k, svh=ws.get_scales(k)[1].float() * g_.cpu())
            if gi < 3: taps = prop.retap(l, taps)
        prop.advance(l)
    say("walk done, drift", [round(x, 3) for x in prop.drift]); return prop
from ktqar.wsp.batch import run_layer, keep
def ids_of(ws, docs, mt):
    mt = mt if ws.dev.type == 'cuda' else 96
    g = ws.gold; return [g.ids(i, 0, min(g.ntok(i), mt)) for i in docs]
@torch.no_grad()
def to_layer(ws, docs, mt, L):
    m = ws.model; hs = [m.embed(t)[0].to(torch.bfloat16) for t in ids_of(ws, docs, mt)]
    for l in range(L): hs = run_layer(m, m.layers[l], l, hs)[0]
    return hs
@torch.no_grad()
def residual(ws, z, tid, tlp, pt, W, S, gen):
    """z [n,H] f32: e = sum_v (p - q)_v W_v [n,H] and S sampled Fisher vectors W_v - mu [S,n,H]; p outside the top-K follows q's shape"""
    q = torch.softmax(ws.model.logits(z.to(torch.bfloat16)).float(), -1); mu = q @ W
    p = tlp.float().exp(); qk = q.gather(1, tid); tail = (1 - qk.sum(1)).clamp_min(1e-6)
    c = pt.float().clamp_min(0) / tail
    P = q * c[:, None]; P.scatter_(1, tid, p); P = P / P.sum(1, keepdim=True)
    v = torch.multinomial(q, S, replacement=True, generator=gen)
    return P @ W - mu, W[v].transpose(0, 1) - mu
@torch.no_grad()
def output_fit(ws, docs, mt, val=None, use_suh=True, rhos=(.003, .01, .03, .1, .3, 1.), S=2, clip=.35):
    """weighted least squares on the logits (Fisher weights) for the last block's linear parameters: final norm gain, 23.down svh, 23.down suh (log gains, frozen rms)"""
    m = ws.model; g = ws.gold; dv = ws.dev; l = m.NL - 1; key = f"{m.L}.{l}.mlp.down_proj"; val = val or []
    allc = list(docs) + list(val); hs = to_layer(ws, allc, mt, l); out, rec = run_layer(m, m.layers[l], l, hs, ["mlp.down_proj"]); x, y = rec["mlp.down_proj"]; del hs
    say("tapped", len(x)); W = m.head.float().to(dv); H = W.shape[1]; V = ws.effective_weight(key, with_suh=True).float().to(dv); K = V.shape[0]
    fn = [n for n in ws.norm_names() if ".layers." not in n][0]; c = ws.get_norm_gain(fn).to(dv).float()
    D = 2 * H + (K if use_suh else 0); gen = torch.Generator(device=dv).manual_seed(0)
    A = {s: (torch.zeros(D, D, dtype=torch.float64, device=dv), torch.zeros(D, dtype=torch.float64, device=dv), [0]) for s in (0, 1)}
    def feats(a, h, r, z, xx, yy):
        ac = a * c / r; ay = ac - h * ((h * ac).sum(-1, keepdim=True) / (H * r * r)); f = [a * z, ay * yy]
        if use_suh: f.append((ay @ V.T) * xx)
        return torch.cat(f, -1)
    off = 0; buf = {0: [], 1: []}
    def flush(s):
        if buf[s]:
            F = torch.cat(buf[s]); buf[s].clear()
            for q in range(0, len(F), 8192): Fq = F[q:q + 8192]; A[s][0].add_((Fq.T @ Fq).double() / S)
    for d, (i, h) in enumerate(zip(allc, out)):
        n = len(h); j, r = g.scored(i, 0, n); s = int(d >= len(docs))
        if len(j):
            jj = torch.from_numpy(j).to(dv); T = g.targets(r, dv)
            for q in range(0, len(j), 1024):
                jq = jj[q:q + 1024]; hh = h.to(dv)[jq].float(); rr = (hh.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt(); z = hh / rr * c
                e, G = residual(ws, z, *[t[q:q + 1024] for t in T], W, S, gen); xx, yy = x[off + jq.to(x.device)].to(dv).float(), y[off + jq.to(y.device)].to(dv).float()
                A[s][1].add_(feats(e, hh, rr, z, xx, yy).double().sum(0)); A[s][2][0] += len(jq)
                for G_ in G: buf[s].append(feats(G_, hh, rr, z, xx, yy))
                if sum(map(len, buf[s])) >= 8192: flush(s)
        off += n
    flush(0); flush(1); del x, y, out
    A0, b0, n0 = A[0][0] / A[0][2][0], A[0][1] / A[0][2][0], A[0][2][0]; say("system built, rows", n0, A[1][2][0], "D", D)
    best = None; blocks = [(0, H), (H, 2 * H)] + ([(2 * H, D)] if use_suh else [])
    dg = torch.cat([torch.full((b - a,), float(A0.diagonal().mean()), dtype=torch.float64, device=dv) for a, b in blocks])
    for rho in rhos:
        M = A0 + torch.diag(rho * dg + 1e-12); th = torch.linalg.solve(M.cpu(), b0.cpu()).to(dv).clamp(-clip, clip)
        pr = [float(-(A[s][1] / max(A[s][2][0], 1)) @ th + .5 * th @ (A[s][0] / max(A[s][2][0], 1)) @ th) for s in (0, 1)]
        say(f"rho {rho}: predicted dKL fit {pr[0]:.5f} held-out {pr[1]:.5f} rms step", [round(float(th[a:b].pow(2).mean().sqrt()), 4) for a, b in blocks])
        if best is None or pr[1] < best[0]: best = (pr[1], rho, th)
    if val:                                                   # refit at the chosen ridge with the validation documents included
        N = A[0][2][0] + A[1][2][0]; th = torch.linalg.solve(((A[0][0] + A[1][0]) / N + torch.diag(best[1] * dg)).cpu(), ((A[0][1] + A[1][1]) / N).cpu()).to(dv).clamp(-clip, clip); best = (best[0], best[1], th)
    def app(th, s=1.):
        t = (th * s).float().cpu(); ws.set_norm_gain(fn, ws.get_norm_gain(fn) * (1 + t[:H]))
        su, sv = ws.get_scales(key); ws.set_scales(key, suh=su.float().cpu() * (1 + t[2 * H:]) if use_suh else None, svh=sv.float().cpu() * (1 + t[H:2 * H]))
    return best, app
HO = EV[1::2]                      # 7, 15, ...: in no fit
def edit(ws):
    cuda = ws.dev.type == "cuda"; a = snap(ws); ev(ws, "root (clean held-out)", HO)
    fwsp.compile_o3(ws, params=("svh",), docs=valid(ws, range(0, 400, 8)), max_tokens=1200 if cuda else 64); say("O3 walk"); b = snap(ws)
    for k in a[0]: ws.set_scales(k, svh=a[0][k][1] + .5 * (b[0][k][1] - a[0][k][1]))
    ev(ws, "O3 0.5", HO)
    best, app = output_fit(ws, valid(ws, range(0, 400, 2)), 1200, val=valid(ws, EV[::2]), rhos=(.1, .2, .4)); app(best[2])
    ev(ws, f"+ output fit rho {best[1]}", HO)
