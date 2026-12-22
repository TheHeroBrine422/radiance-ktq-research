# shaped tables for HEPH (lead, 12-22): each state's 2^k branch values drawn by systematic sampling from q^t (q = how often each signed MXFP4 value is worth using), t = 0 is "all values equally often".
import json, sys
import numpy as np
AV = sys.argv; sys.argv = ["", "3", "0", "1", ""]
import gf2, heph, screen486 as sc
rg = np.random.default_rng(3); r1 = np.random.default_rng(1); Z = []; W = []
for m in sc.D: b, x = sc.D[m]; used = r1.choice(len(b), sc.N, replace=False); ix = np.setdiff1d(rg.choice(len(b), 12000, replace=False), used)[:2048 * 4]; rg.shuffle(ix); Z.append(b[ix] * .5); r = np.exp2(x[ix].astype(np.float32) - x[ix].max(1, keepdims=True)); W.append(np.repeat(r * r, 32, 1))
Z = np.concatenate(Z).astype(np.float32); W = np.concatenate(W).astype(np.float32); C = json.load(open("codes.json")); L = 12
P = np.array([.115, .186, .166, .134, .154, .124, .094, .030]); V = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); vals = np.concatenate([[0.], V[1:], -V[1:]]); q0 = np.concatenate([[P[0]], P[1:] / 2, P[1:] / 2]); u0 = np.concatenate([[1 / 8], np.full(14, 1 / 16)]); o = np.argsort(vals); vals = vals[o]; q0 = q0[o]; u0 = u0[o]
def err(K, cb, T): _, _, c = gf2.encode(Z.reshape(-1, T), W.reshape(-1, T), K, cb, T); return float(c.sum() / (Z * Z * W).sum())
def shaped(K, t, seed):
    r = np.random.default_rng(seed); q = u0 ** (1 - t) * q0 ** t; q /= q.sum(); cdf = np.cumsum(q); out = []
    for k in gf2.pattern(K):
        H = 1 << (L - k); n = 1 << k; off = (r.permutation(H) + r.random(H)) / H; pts = (np.arange(n)[None] + off[:, None]) / n; i = np.minimum(np.searchsorted(cdf, pts, side="right"), 14); i = np.take_along_axis(i, np.argsort(r.random(i.shape), 1), 1); out.append(vals[i].reshape(-1))
    return np.stack(out).astype(np.float32)
cbs = {}
for K in (3, 3.5):
    xo = gf2.books(gf2.plane_masks(K, [[tuple(q) for q in x] for x in C[f"{K:g}"]]))
    print(f"K {K}: scale of the XOR table {np.unique(np.abs(xo))}"); f = float(np.abs(xo).max() / 6)
    for T in (64, 128):
        kt = max(gf2.pattern(K)); tb = np.mean([err(K, heph.codebook(12, kt, s), T) for s in (1, 2, 3)]); xr = err(K, xo, T); print(f"K {K} ring {T}: w465's table {tb:.5f}, XOR {xr:.5f}")
        for t in (0, .5, .8, 1., 1.2): e = [err(K, shaped(K, t, s) * f, T) for s in (1, 2, 3)]; print(f"   shaped t {t}: {np.mean(e):.5f} (seeds {min(e):.5f} .. {max(e):.5f}) = {np.mean(e) / xr:.3f} x XOR, {np.mean(e) / tb:.3f} x table", flush=True)
