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
COEF1 = '''{"0.o.U":0.0,"0.o.P":0.372,"0.o.L":0.085,"0.down.U":-0.093,"0.down.P":-0.268,"0.down.L":-0.127,"0.gate.U":0.237,"0.z.U":0.47,"0.dt.U":0.011,"1.o.U":0.017,"1.o.P":0.381,"1.o.L":-0.038,"1.down.U":-0.154,"1.down.P":-0.164,"1.down.L":-0.096,"1.gate.U":0.156,"1.z.U":0.298,"1.dt.U":0.083,"2.o.U":-0.093,"2.o.P":0.156,"2.o.L":-0.163,"2.down.U":-0.034,"2.down.P":-0.029,"2.down.L":-0.05,"2.gate.U":0.416,"2.z.U":0.589,"2.dt.U":-0.173,"3.o.U":0.102,"3.o.P":0.107,"3.o.L":-0.252,"3.down.U":-0.156,"3.down.P":-0.281,"3.down.L":0.076,"3.gate.U":0.339,"3.q.temp":-0.069,"4.o.U":-0.052,"4.o.P":0.298,"4.o.L":-0.22,"4.down.U":-0.153,"4.down.P":-0.174,"4.down.L":0.054,"4.gate.U":0.412,"4.z.U":0.4,"4.dt.U":-0.141,"5.o.U":-0.072,"5.o.P":0.31,"5.o.L":0.051,"5.down.U":-0.124,"5.down.P":-0.262,"5.down.L":-0.199,"5.gate.U":0.166,"5.z.U":0.091,"5.dt.U":-0.11,"6.o.U":-0.019,"6.o.P":0.159,"6.o.L":-0.178,"6.down.U":-0.076,"6.down.P":-0.024,"6.down.L":-0.138,"6.gate.U":0.151,"6.z.U":0.278,"6.dt.U":0.028,"7.o.U":-0.513,"7.o.P":-0.414,"7.o.L":0.389,"7.down.U":0.103,"7.down.P":-0.198,"7.down.L":-0.295,"7.gate.U":0.203,"7.q.temp":-0.288,"8.o.U":0.107,"8.o.P":0.167,"8.o.L":-0.057,"8.down.U":0.02,"8.down.P":-0.176,"8.down.L":-0.043,"8.gate.U":-0.095,"8.z.U":-0.035,"8.dt.U":-0.064,"9.o.U":-0.131,"9.o.P":0.279,"9.o.L":0.278,"9.down.U":-0.053,"9.down.P":-0.333,"9.down.L":0.011,"9.gate.U":-0.138,"9.z.U":0.034,"9.dt.U":0.073,"10.o.U":0.02,"10.o.P":0.25,"10.o.L":-0.05,"10.down.U":-0.026,"10.down.P":-0.125}'''
def report(H, g, HA, gA, HB, gB, D, lams=(0.03, 0.1, 0.3, 1.0)):
    best = None
    for lam in lams:
        a, c = solve(HA, gA, lam), solve(HB, gB, lam); cv = 0.5 * (quad(HB, gB, a) + quad(HA, gA, c)); fit = quad(H, g, solve(H, g, lam))
        print(f"lam {lam}: cross-half {cv:+.5f} fit {fit:+.5f}")
        if best is None or cv < best[0]: best = (cv, lam)
    lam = best[1]; a = solve(H, g, lam); kinds = {}
    for i, d in enumerate(D): kinds.setdefault(d["name"].split(".", 1)[1], []).append(i)
    for k, ix in kinds.items():
        def cvs(ix):
            jx = torch.tensor(ix, device=H.device); s = lambda H_: H_[jx][:, jx]
            return 0.5 * (quad(s(HB), gB[jx], solve(s(HA), gA[jx], lam)) + quad(s(HA), gA[jx], solve(s(HB), gB[jx], lam)))
        rest = [i for i in range(len(D)) if i not in set(ix)]
        print(f"{k:9s} n {len(ix):2d} alone cv {cvs(ix):+.5f}; lost without it {cvs(rest)-best[0]:+.5f}; mean coef {float(a[torch.tensor(ix, device=H.device)].mean()):+.2f}")
    return a
def halves(fd, J, dk, D):
    h = fd.dd % 2 == 0; HA, gA, nA = normal(fd, J, dk, D, h); HB, gB, nB = normal(fd, J, dk, D, ~h)
    return (HA * nA + HB * nB) / (nA + nB), (gA * nA + gB * nB) / (nA + nB), HA, gA, HB, gB

def edit(ws):
    cpu = ws.dev.type == "cpu"; L = 64 if cpu else 512
    docs = [1, 2, 3, 6] if cpu else pick_docs(ws, 48, L)
    par = Params(ws); D = make_dirs(ws, docs[:32], L); c1 = json.loads(COEF1)
    D1 = [d for d in D if d["name"] in c1]; par.set(D1, [c1[d["name"]] for d in D1]); tick(f"{len(D1)} known coefficients applied")
    par = Params(ws); new = []
    for d in D:
        if d["name"] in c1: continue
        if d["tier"] == 1 or d["l"] >= 14: new.append((0 if d["tier"] == 1 else 1, d))
    tied = {}
    for d in D:
        if d["tier"] == 2 and d["l"] < 14: tied.setdefault((d["name"].split(".", 1)[1], d["l"] // 7), []).append(d)
    for (k, b), ds in tied.items(): new.append((0.5, dict(name=f"b{b}.{k}*", l=min(d["l"] for d in ds), tier=2, step=1.0, items=[i for d in ds for i in d["items"]])))
    new = [d for _, d in sorted(new, key=lambda t: t[0])]
    if cpu: new = new[::40]
    docs2 = docs if cpu else pick_docs(ws, 48, L, mod_excl=0, seed=1)
    fd = FD(ws, docs2, L); fd.cache(); tick(f"block KL {float(fd.kl0.mean()):.5f}")
    J, dk, new = measure(fd, par, new, 190)
    a = report(*halves(fd, J, dk, new), new)
    print("COEF " + json.dumps({d["name"]: round(float(x), 3) for d, x in zip(new, a)}).replace(" ", ""))
    par.set(new, a.tolist()); fd.cache(); tick(f"block KL after {float(fd.kl0.mean()):.5f}")
