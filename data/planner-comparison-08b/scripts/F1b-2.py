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


GROUPS = ("general", "multilingual", "code", "chat", "math", "tools")
GW = {"general": 0.30, "multilingual": 0.20, "code": 0.20, "chat": 0.10, "math": 0.10, "tools": 0.10}


def group_of(cat):
    if cat in ("multilingual", "code", "chat", "tools"): return cat
    if cat in ("math", "reasoning"): return "math"
    return "general"


@torch.no_grad()
def twin_stats(ws, docs, max_tokens, bs=8):
    """per group g: S[g][key][nm] per-channel sums over the group's tokens (student / teacher on the same tokens, each in its own forward)"""
    from ktquant_vjp.model import Model
    m = ws.model; g = ws.gold
    docs = sorted(docs, key=lambda i: (group_of(g.docs[i].get("category")), -min(g.ntok(i), max_tokens)))
    grp = [group_of(g.docs[i].get("category")) for i in docs]
    ids = [g.ids(i, 0, min(g.ntok(i), max_tokens)) for i in docs]
    chunks, cur = [], []
    for j in range(len(docs)):
        if cur and (len(cur) >= bs or grp[cur[0]] != grp[j]): chunks.append(cur); cur = []
        cur.append(j)
    if cur: chunks.append(cur)
    hs = [m.embed(t)[0].to(BF) for t in ids]; ht = [Model.embed(m, t)[0].to(BF) for t in ids]
    S, drift = {}, []
    ntok = {}
    for j in range(len(docs)): ntok[grp[j]] = ntok.get(grp[j], 0) + len(ids[j])
    print("fit tokens per group", ntok)
    for l in range(m.NL):
        pre = f"{m.L}.{l}."
        subs = [k[len(pre):] for k in m.qlin if k.startswith(pre)]
        tl = fwsp.teacher_layer(ws, l)
        ns, nt = [None] * len(hs), [None] * len(hs)
        for ix in chunks:
            o_s, rs = run_layer(m, m.layers[l], l, [hs[i] for i in ix], subs)
            o_t, rt = run_layer(m, tl, l, [ht[i] for i in ix], subs)
            for j, i in enumerate(ix): ns[i], nt[i] = o_s[j], o_t[j]
            Sg = S.setdefault(grp[ix[0]], {})
            for s in subs:
                xs, ys = rs[s]; xt, yt = rt[s]
                d = Sg.setdefault(pre + s, {})
                for nm, u in (("xss", xs), ("xtt", xt), ("yss", ys), ("ytt", yt)):
                    acc = None
                    for r in range(0, len(u), 8192):
                        t = u[r:r + 8192].float().pow(2).sum(0).double()
                        acc = t if acc is None else acc + t
                    d[nm] = d.get(nm, 0) + acc
            del rs, rt
        hs, ht = ns, nt; del tl
        num = sum(float((a.float() - b.float()).pow(2).sum()) for a, b in zip(hs, ht)); den = sum(float(b.float().pow(2).sum()) for b in ht)
        drift.append(num / den)
        if ws.dev.type == "cuda": torch.cuda.empty_cache()
    return S, drift


def mom(tt, ss):
    ok = (tt > 0) & (ss > 0)
    return torch.where(ok, 0.5 * torch.log(tt.clamp_min(1e-30) / ss.clamp_min(1e-30)), torch.zeros_like(tt)).clamp(-CL, CL).float().cpu()


def lsq(st, ss):
    c = (st / ss.clamp_min(1e-30)).clamp(1 / 1.5, 1.5)
    return torch.where(ss > 0, c.log(), torch.zeros_like(c)).float().cpu()


def cen(v): return v - v.mean()


def gmom(S, key, tt, ss):
    """group-balanced moment direction: weighted mean over text groups of log rms(teacher) / rms(student)"""
    gs = [g for g in GROUPS if g in S]; w = np.asarray([GW[g] for g in gs]); w = w / w.sum()
    return sum(float(wi) * mom(S[g][key][tt], S[g][key][ss]) for wi, g in zip(w, gs))


def root_scales(ws):
    import os
    from ktqar.wsp.levelio import EditableLevel
    for d in (os.environ.get("WSP_ROOT"), "/inputs/root", ws.level.root):
        if d and os.path.exists(os.path.join(d, "model.safetensors.index.json")):
            try: return EditableLevel(d, ws.model_dir)
            except Exception as e: print("root level", d, "failed:", e)
    return None


def directions(ws, S):
    m = ws.model; D = {f: [] for f in FAMS}
    root = root_scales(ws)
    keys = list(next(iter(S.values())).keys())
    for key in keys:
        sub = key[len(m.L) + 1:].split(".", 1)[1]; l = int(key[len(m.L) + 1:].split(".")[0])
        if sub in WR:
            D["wc"].append(("svh", key, cen(gmom(S, key, "ytt", "yss"))))
            fam = "ud" if sub == "mlp.down_proj" else ("uog" if sub == "linear_attn.out_proj" else "uoa")
            D[fam].append(("suh", key, cen(gmom(S, key, "xtt", "xss"))))
            if fam != "ud" and root is not None:
                r = torch.log(ws.get_scales(key)[0].abs().clamp_min(1e-12) / root.get_scales(key)[0].abs().clamp_min(1e-12))
                D["r_uo"].append(("suh", key, torch.where(torch.isfinite(r), r, torch.zeros_like(r))))
        if sub in INNER: D["iz" if sub.endswith("in_proj_z") else "iq"].append(("svh", key, gmom(S, key, "ytt", "yss")))
        if sub == "self_attn.q_proj":
            n = f"{m.LP}layers.{l}.self_attn.q_norm.weight"; D["qt"].append(("norm", n, torch.ones_like(ws.get_norm_gain(n))))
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


FAMS = ("r_uo", "uog", "uoa", "ud", "iq", "wc", "iz", "qt")
STEP = {"r_uo": -0.3, "uog": 0.4, "uoa": 0.4, "ud": 0.3, "iq": 0.5, "wc": 0.3, "iz": 0.5, "qt": 0.04}
BUDGET = 300


def edit(ws):
    N = ws.n_docs(); cpu = ws.dev.type == "cpu"; g = ws.gold
    grp = [group_of(d.get("category")) for d in g.docs]
    extra = lambda res: [i for i in range(N) if i % 6 in res and grp[i % len(grp)] in ("code", "tools")]
    FIT = list(range(1, N, 6)) + extra((2,)); EV = list(range(3, N, 6)) + extra((4, 5))
    if cpu: FIT = FIT[:2]
    S, drift = twin_stats(ws, FIT, 128 if cpu else 1200)
    print(el(), "twin pass done; drift", " ".join(f"{x:.3f}" for x in drift))
    D = directions(ws, S); base = get_base(ws, D)
    del S
    for fam, items in D.items():
        v = torch.cat([x[2].flatten() for x in items]) if items else torch.zeros(2)
        print(f"{fam:4s} n={len(items):3d} mean {float(v.mean()):+.4f} std {float(v.std()):.4f}")
    ref = {}
    def ev(cfg):
        apply(ws, base, D, cfg)
        r = ws.kl(EV, 1024); pd = r["per_doc"]; k = np.asarray(pd["kl_sum"]) / np.asarray(pd["rows"])
        if not ref: ref["k"] = k; ref["kl"] = r["kl"]; ref["g"] = np.asarray([grp[i % len(grp)] for i in pd["doc"]])
        rat = k / ref["k"]; pooled = r["kl"] / ref["kl"]; J = 0.5 * pooled + 0.5 * float(np.clip(rat, 0.5, 1.5).mean())
        bg = " ".join(f"{gn[:4]} {np.mean(rat[ref['g'] == gn]):.3f}" for gn in GROUPS if (ref["g"] == gn).any())
        print(el(), f"{str({f: round(s, 3) for f, s in cfg.items()}):70s} J {J:.4f} pooled {pooled:.4f} med {np.median(rat):.4f} worse {np.mean(rat > 1):.2f} | {bg}", flush=True)
        return J
    cfg = {}; k0 = ev(cfg)
    for fam in FAMS:
        if time.time() - T0 > BUDGET: print("time guard: stop at", fam); break
        if not D[fam]: continue
        s1 = STEP[fam]; pts = {0.0: k0}
        pts[s1] = ev({**cfg, fam: s1})
        s2 = 2 * s1 if pts[s1] < k0 else -s1
        pts[s2] = ev({**cfg, fam: s2})
        k1, k2 = pts[s1], pts[s2]
        a = ((k2 - k0) / s2 - (k1 - k0) / s1) / (s2 - s1); b = (k1 - k0) / s1 - a * s1
        if a > 0:
            st = -b / (2 * a); lo, hi = min(0, s1, s2), max(0, s1, s2); st = float(np.clip(st, lo - 0.25 * abs(s1), hi + 0.5 * abs(s1)))
            if min(abs(st - p) for p in pts) > 0.12 * abs(s1): pts[st] = ev({**cfg, fam: st})
        sb = min(pts, key=pts.get)
        if pts[sb] < k0 - 0.0007 and sb != 0.0: cfg[fam] = sb; k0 = pts[sb]
        print(f"  -> {fam}: {cfg.get(fam, 0.0):.3f}  (J {k0:.4f})", flush=True)
    print("FINAL cfg", cfg, "EV J", k0)
    apply(ws, base, D, cfg)
