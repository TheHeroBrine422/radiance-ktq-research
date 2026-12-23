"""probe 1: one lean twin pass (teacher / student on the same tokens) -> moment / LS directions per family, then line searches with real KL on held-out fit docs"""
import math, time
import numpy as np
import torch
from ktqar.wsp import fwsp
from ktqar.wsp.batch import run_layer

BF = torch.bfloat16
WR = ("self_attn.o_proj", "linear_attn.out_proj", "mlp.down_proj")
INNER = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z")
CL = math.log(1.5)
T0 = time.time()


def el(): return f"[{time.time() - T0:.0f}s]"


@torch.no_grad()
def twin_stats(ws, docs, max_tokens, bs=8):
    from ktquant_vjp.model import Model
    m = ws.model; g = ws.gold
    ids = [g.ids(i, 0, min(g.ntok(i), max_tokens)) for i in docs]
    ids = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -len(ids[i]))]
    hs = [m.embed(t)[0].to(BF) for t in ids]; ht = [Model.embed(m, t)[0].to(BF) for t in ids]
    S, A, drift = {}, {}, []
    for l in range(m.NL):
        pre = f"{m.L}.{l}."
        subs = [k[len(pre):] for k in m.qlin if k.startswith(pre)]
        if m.layer_types[l] == "linear_attention": subs.append("linear_attn.in_proj_a")
        tl = fwsp.teacher_layer(ws, l)
        ns, nt = [None] * len(hs), [None] * len(hs)
        for c in range(0, len(hs), bs):
            ix = list(range(c, min(c + bs, len(hs))))
            o_s, rs = run_layer(m, m.layers[l], l, [hs[i] for i in ix], subs)
            o_t, rt = run_layer(m, tl, l, [ht[i] for i in ix], subs)
            for j, i in enumerate(ix): ns[i], nt[i] = o_s[j], o_t[j]
            for s in subs:
                xs, ys = rs[s]; xt, yt = rt[s]
                if s.endswith("in_proj_a"):
                    a = A.setdefault(l, ([], [])); a[0].append(ys.float()); a[1].append(yt.float()); continue
                d = S.setdefault(pre + s, {})
                for nm, u, v in (("xss", xs, xs), ("xtt", xt, xt), ("xst", xs, xt), ("yss", ys, ys), ("ytt", yt, yt), ("yst", ys, yt)):
                    acc = None
                    for r in range(0, len(u), 8192):
                        t = (u[r:r + 8192].float() * v[r:r + 8192].float()).sum(0).double()
                        acc = t if acc is None else acc + t
                    d[nm] = d.get(nm, 0) + acc
            del rs, rt
        hs, ht = ns, nt; del tl
        num = sum(float((a.float() - b.float()).pow(2).sum()) for a, b in zip(hs, ht)); den = sum(float(b.float().pow(2).sum()) for b in ht)
        drift.append(num / den)
        if ws.dev.type == "cuda": torch.cuda.empty_cache()
    return S, {l: (torch.cat(a), torch.cat(b)) for l, (a, b) in A.items()}, drift


def mom(tt, ss):
    ok = (tt > 0) & (ss > 0)
    return torch.where(ok, 0.5 * torch.log(tt.clamp_min(1e-30) / ss.clamp_min(1e-30)), torch.zeros_like(tt)).clamp(-CL, CL).float().cpu()


def lsq(st, ss):
    c = (st / ss.clamp_min(1e-30)).clamp(1 / 1.5, 1.5)
    return torch.where(ss > 0, c.log(), torch.zeros_like(c)).float().cpu()


def cen(v): return v - v.mean()


def logrho(st, ss, tt):
    r = (st / (ss * tt).clamp_min(1e-30).sqrt()).clamp(0.3, 1.0)
    return torch.where((ss > 0) & (tt > 0), r.log(), torch.zeros_like(r)).float().cpu()


def directions(ws, S, A):
    m = ws.model; D = {f: [] for f in FAMS}
    for key, d in S.items():
        sub = key[len(m.L) + 1:].split(".", 1)[1]; l = int(key[len(m.L) + 1:].split(".")[0])
        if sub in WR:
            D["wc"].append(("svh", key, cen(mom(d["ytt"], d["yss"]))))
            D["wr"].append(("svh", key, -cen(logrho(d["yst"], d["yss"], d["ytt"]))))
            D["ud" if sub == "mlp.down_proj" else "uo"].append(("suh", key, cen(mom(d["xtt"], d["xss"]))))
            D["ur"].append(("suh", key, -cen(logrho(d["xst"], d["xss"], d["xtt"]))))
        if sub in INNER: D["iz" if sub.endswith("in_proj_z") else "iq"].append(("svh", key, mom(d["ytt"], d["yss"])))
        if sub == "mlp.gate_proj":
            D["gs"].append(("svh", key, mom(d["ytt"], d["yss"])))
            D["np"].append(("norm", f"{m.LP}layers.{l}.post_attention_layernorm.weight", mom(d["xtt"], d["xss"])))
    fn = f"{m.LP}norm.weight"
    D["fn"].append(("norm", fn, torch.ones_like(ws.get_norm_gain(fn))))
    return D


def get_base(ws, D):
    base = {}
    for items in D.values():
        for kind, name, _ in items:
            if (kind, name) in base: continue
            if kind == "svh": base[(kind, name)] = ws.get_scales(name)[1]
            elif kind == "suh": base[(kind, name)] = ws.get_scales(name)[0]
            elif kind == "norm": base[(kind, name)] = ws.get_norm_gain(name)
            else: base[(kind, name)] = ws.get_param(name)
    return base


def apply(ws, base, D, cfg, last={}):
    tot = {}
    for fam, items in D.items():
        s = cfg.get(fam, 0.0)
        for kind, name, vec in items:
            tot[(kind, name)] = tot.get((kind, name), 0) + s * vec
    for (kind, name), v in tot.items():
        z = isinstance(v, (int, float)) or not bool(v.abs().sum() > 0)
        if z and not last.get((kind, name), False): continue                 # untouched and already at base
        last[(kind, name)] = not z
        b = base[(kind, name)]
        if kind == "svh": ws.set_scales(name, svh=b * torch.exp(v))
        elif kind == "suh": ws.set_scales(name, suh=b * torch.exp(v))
        elif kind == "norm": ws.set_norm_gain(name, b * torch.exp(v))
        else: ws.set_param(name, b + v)


FAMS = ("ud", "uo", "iq", "iz", "wc", "ur", "wr", "np", "gs", "fn")
STEP = {"ud": 0.4, "uo": 0.4, "iq": 0.6, "iz": 0.6, "wc": 0.35, "ur": 0.2, "wr": 0.2, "np": 0.6, "gs": 0.5, "fn": 0.02}
BUDGET = 330


def edit(ws):
    N = ws.n_docs(); cpu = ws.dev.type == "cpu"
    FIT = list(range(0, N, 6)); EV = list(range(3, N, 6))
    if cpu: FIT = FIT[:2]
    S, A, drift = twin_stats(ws, FIT, 128 if cpu else 1200)
    print(el(), "twin pass done; drift", " ".join(f"{x:.3f}" for x in drift))
    D = directions(ws, S, A); base = get_base(ws, D)
    del S, A
    for fam, items in D.items():
        v = torch.cat([x[2].flatten() for x in items])
        print(f"{fam:4s} n={len(items):3d} mean {float(v.mean()):+.4f} std {float(v.std()):.4f}")
    ref = {}
    def ev(cfg):
        apply(ws, base, D, cfg)
        r = ws.kl(EV, 1024); pd = r["per_doc"]; k = np.asarray(pd["kl_sum"]) / np.asarray(pd["rows"])
        if not ref: ref["k"] = k; ref["kl"] = r["kl"]
        rat = k / ref["k"]
        print(el(), f"{str({f: round(s, 3) for f, s in cfg.items()}):90s} ratio {r['kl'] / ref['kl']:.4f} med-doc {np.median(rat):.4f} worse {np.mean(rat > 1):.2f}", flush=True)
        return r["kl"] / ref["kl"]
    cfg = {}; k0 = ev(cfg)
    for fam in FAMS:
        if time.time() - T0 > BUDGET: print("time guard: stop at", fam); break
        s1 = STEP[fam]; pts = {0.0: k0}
        pts[s1] = ev({**cfg, fam: s1})
        s2 = 2 * s1 if pts[s1] < k0 else -s1
        pts[s2] = ev({**cfg, fam: s2})
        k1, k2 = pts[s1], pts[s2]
        # parabola k0 + b s + a s^2 through the three points
        a = ((k2 - k0) / s2 - (k1 - k0) / s1) / (s2 - s1); b = (k1 - k0) / s1 - a * s1
        if a > 0:
            st = -b / (2 * a); lo, hi = min(0, s1, s2), max(0, s1, s2); st = float(np.clip(st, lo - 0.25 * s1, hi + 0.5 * s1))
            if min(abs(st - p) for p in pts) > 0.12 * s1: pts[st] = ev({**cfg, fam: st})
        sb = min(pts, key=pts.get)
        if pts[sb] < k0 - 0.0007 and sb != 0.0: cfg[fam] = sb; k0 = pts[sb]
        print(f"  -> {fam}: {sb if fam in cfg else 0.0:.3f}  (KL ratio {k0:.4f})", flush=True)
    print("FINAL cfg", cfg, "EV ratio", k0)
    apply(ws, base, D, cfg)
    # only families in cfg stay edited; the rest are exactly back at base (verified round trip)
