#!/usr/bin/env python3
"""encode473.py CKPT CAP OUT LAYER[,..]|head -- (one card) plain KTQ-V1 encodes (mad, int8 records, psp off, seed 0, refit on) of Qwen4-35B-A3B's trunk layers at K 2.5 and 4, and every scale set the arms need, on the same codes.
Statistics from window473.sh's capture: raw/blk_L.x.bin = the MoE input of every token (bf16 [T, 2048], corpus order), gram/blk.L.*.input.safetensors = trunk input Hessians.
Expert Hessians: gate and up use the layer's pooled input Gram (all fit tokens); down uses y = silu(gate x) * up x on the expert's own tokens, H = (1 - p) H_own + p H_pool, each per row, p = max(0.05, 512 / (512 + rows)).
Held out of all expert statistics: every eighth block of 8,192 tokens (diagnostics only).
swj rows of an expert: its own fit tokens (at most 16,384); below 2,048 the rest is filled with random tokens of the layer.
Writes level-K<k>/layer-LL.safetensors (exllamav3 level names, refit-on scales) and scales-K<k>/layer-LL.safetensors, per tensor <name>|<what>:
  svh_on, suh_on, svh_off, suh_off (f16); e_on, e_off (C9's per-row error e, raw); gates: cg_on, cg_off (grid point), r_on, r_off (aa pp / ap^2, 1 where rho <= 0.5); ups: cu_on, cu_off.
stats-K<k>/layer-LL.jsonl: one line a tensor (proxies, rows, swj residuals on fit and held-out rows)."""
import ctypes, json, os, sys, time
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file
CK, CAP, OUT, WHAT = sys.argv[1:5]; KS = [float(x) for x in os.environ.get("KS", "2.5,4").split(",")]; B = int(os.environ.get("B", "16")); NE = int(os.environ.get("EXPERTS", "256")); TEST = NE < 256
torch.set_grad_enabled(False); P = ctypes.c_void_p; E, F, TOP = 2048, 512, 8; dev = "cuda"
S = ctypes.CDLL(os.environ.get("SHIM", "/hero/q27/w473/lib/libktqshim.so")); S.ktq_open.restype = P; S.ktq_open.argtypes = [ctypes.c_int, ctypes.c_uint64]
S.ktq_batch.argtypes = [P, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int] + [P] * 11
S.ktq_decode_weight.argtypes = [P, P, P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, P]
S.ktq_swj.argtypes = [P, P, ctypes.c_int64, ctypes.c_int64, P, P, P, P, ctypes.c_int64, ctypes.c_double, P, P, P]
CARD = S.ktq_open(0, 6 << 30); assert CARD
IX = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]; HN = {}; T = {}
f32 = lambda a: torch.from_numpy(a.astype(np.float32)).to(dev)


def load(name):
    f = IX[name]
    if f not in HN: HN[f] = safe_open(f"{CK}/{f}", "pt")
    return HN[f].get_tensor(name)


def clock(k, t0): torch.cuda.synchronize(); T[k] = T.get(k, 0) + time.time() - t0


def ktq(W, H, K):
    """W [b, n, k] f32 cuda; H [1 or b, k, k] f64 cuda -> record, {on, off: (suh, svh)} f16 numpy, base [b, n, k] cuda = the decode with unit scales, proxies"""
    b, n, k = W.shape; m = int(round(16 * K)); w = W.cpu().contiguous().numpy(); h = H.cpu().numpy(); t0 = time.time()
    wp = (P * b)(*[w[i].ctypes.data for i in range(b)]); hp = (P * b)(*[h[i if len(h) > 1 else 0].ctypes.data for i in range(b)]); cnt = np.ones(b); sd = np.zeros(b, np.uint64)
    rec = np.empty((b, n // 16, k // 16, m // 2), np.uint32); su, sv, su0, sv0 = (np.empty((b, x), np.uint16) for x in (k, n, k, n)); px = np.empty((b, 2)); sec = ctypes.c_double()
    r = S.ktq_batch(CARD, b, n, k, m, 0, wp, hp, *[x.ctypes.data for x in (cnt, sd, rec, su, sv, su0, sv0, px)], ctypes.addressof(sec)); assert r == 0; clock(f"ktq{K:g}", t0); t0 = time.time()
    q = np.empty((b, n, k), np.float32); one = np.full(max(n, k), 0x3C00, np.uint16)
    for i in range(b): assert S.ktq_decode_weight(rec[i].ctypes.data, one.ctypes.data, one.ctypes.data, n, k, m, q[i].ctypes.data) == 0
    Q = torch.from_numpy(q).to(dev); sc = {"on": (su.view(np.float16), sv.view(np.float16)), "off": (su0.view(np.float16), sv0.view(np.float16))}
    if "checked" not in T:      # the decode is linear in the scales
        d = np.empty((n, k), np.float32); assert S.ktq_decode_weight(rec[0].ctypes.data, su[0].ctypes.data, sv[0].ctypes.data, n, k, m, d.ctypes.data) == 0
        z = scaled(Q, sc["on"])[0]; e = float((z - torch.from_numpy(d).to(dev)).abs().max() / z.abs().max()); assert e < 1e-5, e; T["checked"] = 0
    clock("decode", t0); return rec, sc, Q, px


def scaled(Q, s): return Q * f32(s[1])[:, :, None] * f32(s[0])[:, None, :]


def row_err(W, Wq, H):
    """C9's e per output row, and the whole matrix's proxy"""
    H = H.expand(len(W), -1, -1); a, b = (torch.cat([(torch.bmm(X[:, i:i + 8192].double(), H) * X[:, i:i + 8192].double()).sum(2) for i in range(0, X.shape[1], 8192)], 1) for X in (Wq - W, W))
    return (a / b.clamp_min(1e-300)), (a.sum(1) / b.sum(1)).cpu().numpy()


GRID = torch.arange(81, dtype=torch.float64).mul(.01).add(.6).float().to(dev)
def swj(X, g, u, Qg, Qu):
    """the library's swj_fit: cg (grid point), cu, r = aa pp / ap^2 (1 where rho <= 0.5), (resid before, after)"""
    n = g.shape[0]; ap = torch.zeros((81, n), dtype=torch.float64, device=dev); pp = ap.clone(); aa = torch.zeros(n, dtype=torch.float64, device=dev)
    for i in range(0, len(X), 2048):
        x = X[i:i + 2048]; a = torch.nn.functional.silu(x @ g.T) * (x @ u.T); gh, uh = x @ Qg.T, x @ Qu.T; aa += (a.double() ** 2).sum(0)
        p = torch.nn.functional.silu(GRID[:, None, None] * gh) * uh; ap += (p * a).sum(1).double(); pp += (p * p).sum(1).double()
    cu = torch.where(pp > 1e-30, ap / pp.clamp_min(1e-30), 1.0); best = (aa - ap * cu).argmin(0); j = torch.arange(n, device=dev); A, Q, C = ap[best, j], pp[best, j], cu[best, j].clamp(.5, 2)
    ok = (Q > 1e-30) & (A * A > 1e-300) & (A > .5 * (aa * Q).clamp_min(0).sqrt()); r = torch.where(ok, aa * Q / (A * A).clamp_min(1e-300), 1.0); s = aa.sum()
    return GRID[best], C.float(), r.float(), (float((aa - 2 * ap[40] + pp[40]).sum() / s), float((aa - 2 * C * A + C * C * Q).sum() / s))


def resid(X, g, u, Qg, Qu, cg=None, cu=None):
    a = torch.nn.functional.silu(X @ g.T) * (X @ u.T); gh, uh = X @ Qg.T, X @ Qu.T
    if cg is not None: gh, uh = gh * cg, uh * cu
    return float(((torch.nn.functional.silu(gh) * uh - a).double() ** 2).sum() / (a.double() ** 2).sum())


class Out:
    def __init__(s, tag): s.tag = tag; s.lv = {K: {} for K in KS}; s.sc = {K: {} for K in KS}; s.st = {K: [] for K in KS}
    def put(s, K, name, rec, sc, i, e, **st):
        s.lv[K][name + ".trellis"] = torch.from_numpy(np.ascontiguousarray(rec[i].transpose(1, 0, 2)).view(np.int16).copy())
        for x, j in (("suh", 0), ("svh", 1)):
            s.lv[K][f"{name}.{x}"] = torch.from_numpy(sc["on"][j][i].copy())
            for a in ("on", "off"): s.sc[K][f"{name}|{x}_{a}"] = torch.from_numpy(sc[a][j][i].copy())
        for a in ("on", "off"): s.sc[K][f"{name}|e_{a}"] = e[a][i].float().cpu()
        s.st[K].append(dict(name=name, K=K, **st))
    def save(s):
        for K in KS:
            for d, x in (("level", s.lv[K]), ("scales", s.sc[K])):
                p = f"{OUT}/{d}-K{K:g}/{s.tag}.safetensors"; os.makedirs(os.path.dirname(p), exist_ok=True); save_file(x, p + ".part"); os.replace(p + ".part", p)
            os.makedirs(f"{OUT}/stats-K{K:g}", exist_ok=True); open(f"{OUT}/stats-K{K:g}/{s.tag}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in s.st[K]))


def hess(name):
    f = safe_open(f"{CAP}/gram/{name}.safetensors", "pt"); m = f.metadata(); k = int(m["k"]); u = f.get_tensor("hessian_upper").double().to(dev); H = torch.zeros((k, k), dtype=torch.float64, device=dev)
    i = torch.triu_indices(k, k, device=dev); H[i[0], i[1]] = u; H = (H + H.triu(1).T) / int(m["rows"]); assert float(H.diagonal().min()) >= 0; return H[None], int(m["rows"])


def plain(o, name, hname):
    H, rows = hess(hname); W = load(name + ".weight").float().to(dev)[None]
    for K in KS:
        rec, sc, Q, px = ktq(W, H, K); e = {a: row_err(W, scaled(Q, sc[a]), H) for a in ("on", "off")}
        o.put(K, name, rec, sc, 0, {a: e[a][0] for a in e}, rows=rows, proxy_on=float(e["on"][1][0]), proxy_off=float(e["off"][1][0]), tool=px[0].tolist())


def layer(L):
    o = Out(f"layer-{L:02d}"); t00 = time.time(); pre = f"model.language_model.layers.{L}"
    if f"{pre}.self_attn.q_proj.weight" in IX:
        for p in ("q_proj", "k_proj", "v_proj"): plain(o, f"{pre}.self_attn.{p}", f"blk.{L}.attn_qkv.input")
        plain(o, f"{pre}.self_attn.o_proj", f"blk.{L}.attn_output.input")
    else:
        for p in ("in_proj_qkv", "in_proj_z"): plain(o, f"{pre}.linear_attn.{p}", f"blk.{L}.ssm_inz.input")
        plain(o, f"{pre}.linear_attn.out_proj", f"blk.{L}.ssm_out.input")
    clock("trunk", t00); t0 = time.time()
    X = torch.from_numpy(np.fromfile(f"{CAP}/raw/blk_{L}.x.bin", np.int16)).view(torch.bfloat16).reshape(-1, E).to(dev); N = len(X); t = torch.arange(N, device=dev); ho = (t >> 13) % 8 == 7; R = load(f"{pre}.mlp.gate.weight").float().to(dev)
    # radiance's router: bf16 logits, ties to the lower expert index
    ids = torch.cat([(X[i:i + 65536].float() @ R.T).bfloat16().float().sort(dim=1, descending=True, stable=True).indices[:, :TOP] for i in range(0, N, 65536)]); fit = torch.nonzero(~ho).flatten(); rng = torch.Generator(device=dev).manual_seed(473 + L)
    Hp = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for i in range(0, len(fit), 1 << 16): x = X[fit[i:i + (1 << 16)]].float(); Hp += (x.T @ x).double()
    Hp = ((Hp + Hp.T) / 2 / len(fit))[None]; order = torch.argsort(ids.flatten() * (1 << 24) + t.repeat_interleave(TOP)); own = order // TOP; c = torch.bincount(ids.flatten(), minlength=256).tolist(); of = np.concatenate([[0], np.cumsum(c)])
    rows = []; hr = []
    for e in range(256): r = own[of[e]:of[e + 1]]; h = ho[r]; rows.append(r[~h]); hr.append(r[h])
    GU = load(f"{pre}.mlp.experts.gate_up_proj").float().to(dev); DN = load(f"{pre}.mlp.experts.down_proj").float().to(dev); act = torch.nn.functional.silu
    def own_h(g, u, r):
        h = torch.zeros((F, F), dtype=torch.float64, device=dev)
        for i in range(0, len(r), 1 << 16): x = X[r[i:i + (1 << 16)]].float(); y = act(x @ g.T) * (x @ u.T); h += (y.T @ y).double()
        return (h + h.T) / 2
    Hown = torch.stack([own_h(GU[e, :F], GU[e, F:], rows[e]) for e in range(256)]); nr = torch.tensor([len(r) for r in rows], dtype=torch.float64, device=dev); Hpool = Hown.sum(0) / nr.sum(); pr = (512 / (512 + nr)).clamp_min(.05)[:, None, None]
    Hdn = pr * Hpool + (1 - pr) * Hown / nr.clamp_min(1)[:, None, None]; clock("stats", t0)
    json.dump({"layer": L, "tokens": N, "fit_tokens": len(fit), "rows_all": c, "rows_fit": [len(r) for r in rows]}, open(f"{OUT}/rows-{L:02d}.json", "w"))
    if TEST or L % 8 == 3:      # my recomputed routing and activations against radiance's own per-expert Grams
        for e in range(min(NE, 6)):
            for rk in range(4):
                p = f"{CAP}/gram/gram.r{rk}.blk.{L}.ffn_down_exps.{e}.bin"
                if os.path.exists(p): b = open(p, "rb").read(32); G = torch.from_numpy(np.fromfile(p, np.float32, offset=32).reshape(F, F)).double().to(dev); break
            H = own_h(GU[e, :F], GU[e, F:], own[of[e]:of[e + 1]]); print(f"L{L} e{e}: radiance rows {int.from_bytes(b[16:24], 'little')}, mine {c[e]}; Gram rel diff (upper) {float((H - G).triu().norm() / G.triu().norm()):.2e}", flush=True)
    def mlp(names, g, u, d, Hd, rw, held):
        b = len(g); fx = []
        for i in range(b):
            r = rw[i]; r = r[torch.randperm(len(r), generator=rng, device=dev)[:16384]]
            if len(r) < 2048: r = torch.cat([r, fit[torch.randint(len(fit), (2048 - len(r),), generator=rng, device=dev)]])
            fx.append(r)
        for K in KS:
            q = {}
            for part, W, H in (("gate_proj", g, Hp), ("up_proj", u, Hp), ("down_proj", d, Hd)):
                rec, sc, Q, px = ktq(W, H, K); t0 = time.time(); e = {a: row_err(W, scaled(Q, sc[a]), H) for a in ("on", "off")}; q[part] = (sc, Q); clock("err", t0)
                for i in range(b): o.put(K, f"{names[i]}.{part}", rec, sc, i, {a: e[a][0] for a in e}, rows=len(rw[i]), proxy_on=float(e["on"][1][i]), proxy_off=float(e["off"][1][i]), tool=px[i].tolist())
            t0 = time.time()
            for a in ("on", "off"):
                Qg, Qu = (scaled(q[p][1], q[p][0][a]) for p in ("gate_proj", "up_proj"))
                for i in range(b):
                    x = X[fx[i]].float(); cg, cu, r, rs = swj(x, g[i], u[i], Qg[i], Qu[i]); s = o.sc[K]; s[f"{names[i]}.gate_proj|cg_{a}"], s[f"{names[i]}.gate_proj|r_{a}"], s[f"{names[i]}.up_proj|cu_{a}"] = cg.cpu(), r.cpu(), cu.cpu()
                    st = {"name": names[i] + ".swj", "K": K, "set": a, "rows": len(fx[i]), "own": len(rw[i]), "fit": rs, "r_mean": float(r.mean()), "cg_mean": float(cg.mean()), "cu_mean": float(cu.mean())}
                    if len(held[i]) >= 64: h = X[held[i][:4096]].float(); st["held"] = [resid(h, g[i], u[i], Qg[i], Qu[i]), resid(h, g[i], u[i], Qg[i], Qu[i], cg, cu)]
                    o.st[K].append(st)
                    if TEST and i == 0:
                        v = [z.cpu().contiguous().numpy() for z in (x, g[i], u[i], Qg[i], Qu[i])]; lg, lu, lr = np.empty(F, np.float32), np.empty(F, np.float32), np.empty(2)
                        assert S.ktq_swj(CARD, v[0].ctypes.data, len(x), E, *[z.ctypes.data for z in v[1:]], F, 1.0, lg.ctypes.data, lu.ctypes.data, lr.ctypes.data) == 0; mg = (cg.double() * r).clamp(.5, 2).cpu().numpy()
                        print(f"swj vs library K{K:g} {a} {names[i]}: gate (beta 1) max diff {np.abs(lg - mg).max():.2e}, channels off by > 1e-3: {(np.abs(lg - mg) > 1e-3).sum()} of {F}, up max {np.abs(lu - cu.cpu().numpy()).max():.2e}, resid {lr} vs {rs}", flush=True)
            clock("swj", t0)
    mp = f"{pre}.mlp.shared_expert"; g, u, d = (load(f"{mp}.{p}.weight").float().to(dev)[None] for p in ("gate_proj", "up_proj", "down_proj")); mlp([mp], g, u, d, (own_h(g[0], u[0], fit) / len(fit))[None], [fit], [torch.nonzero(ho).flatten()])
    for a in range(0, NE, B):
        z = slice(a, min(a + B, NE)); mlp([f"{pre}.mlp.experts.{e}" for e in range(z.start, z.stop)], GU[z, :F], GU[z, F:], DN[z], Hdn[z], rows[z], hr[z])
    if not TEST: o.save()
    print(f"L{L} DONE {time.time() - t00:.0f} s, rows per expert min {int(nr.min())} median {int(nr.median())} max {int(nr.max())}, under 2,048: {int((nr < 2048).sum())}", {k: round(v) for k, v in T.items()}, flush=True)


if WHAT == "head": o = Out("head"); plain(o, "lm_head", "output.input"); o.save()
else:
    for L in map(int, WHAT.split(",")):
        if TEST or not all(os.path.exists(f"{OUT}/stats-K{K:g}/layer-{L:02d}.jsonl") for K in KS): layer(L)
