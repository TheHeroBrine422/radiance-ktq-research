# rate-distortion bound for MXFP4-grid codes on w486's own screen blocks (same draw, weights and error measure as screen486.py): Blahut-Arimoto per scale class, one slope for all (long blocks may move bits
# between groups) and the same rate in every group.
import numpy as np, sys
N = 2048; D = {m: (np.load(f"sample/blocks_{m}.npy", mmap_mode="r"), np.load(f"sample/bexp_{m}.npy")) for m in ("w1", "w2")}; rg = np.random.default_rng(1); G = {}
for m in D:
    ix = np.sort(rg.choice(len(D[m][0]), 20000, replace=False)); b, x = D[m]; z = np.asarray(b[ix]) * .5; r = np.exp2((x[ix].astype(np.float32) - x[ix].max(1, keepdims=True))); w = np.repeat(r * r, 32, 1); G[m] = (z, w); print(m, z.shape, "levels", len(np.unique(z)), "scale mix", dict(zip(*[a.tolist() for a in np.unique(r, return_counts=True)])))
A = np.array(sorted({s * a for a in (0, .5, 1, 1.5, 2, 3, 4, 6) for s in (1, -1)})); 
def ba(p, a, lam):   # source probs p on levels a, atoms A, cost lam d^2 (nats) -> rate bits, distortion
    d = (a[:, None] - A[None]) ** 2; e = np.exp(-lam * d); q = np.ones(len(A)) / len(A)
    for _ in range(600): t = e * q; t /= t.sum(1, keepdims=True); q = p @ t
    z = np.where(t > 0, t * np.log2(np.maximum(t, 1e-300) / np.maximum(q, 1e-300)), 0); return float(p @ z.sum(1)), float(p @ (t * d).sum(1)), q
def solve(f, K):
    lo, hi = 1e-3, 1e3
    for _ in range(45):
        mid = (lo * hi) ** .5; lo, hi = (mid, hi) if f(mid)[0] < K else (lo, mid)
    return f(hi)
for K in (3, 3.25, 3.5):
    out = []
    for m, (z, w) in G.items():
        cl = [(c, z[w == c]) for c in np.unique(w)]; tot = z.size; en = float((z * z * w).sum() / tot); P = []
        for c, y in cl: a, n = np.unique(y, return_counts=True); P.append((c, len(y) / tot, n / n.sum(), a))
        def one(l): rd = [ba(p, a, l * c) for c, f, p, a in P]; return sum(f * r[0] for (c, f, p, a), r in zip(P, rd)), sum(f * c * r[1] for (c, f, p, a), r in zip(P, rd))
        sh = solve(one, K)[1] / en; fx = 0.
        for c, f, p, a in P:
            H = -(p * np.log2(p)).sum(); fx += 0 if H <= K else f * c * solve(lambda l: ba(p, a, l), K)[1]
        H = sum(f * -(p * np.log2(p)).sum() for c, f, p, a in P); out.append((sh, fx / en)); print(f"K {K} {m}: entropy {H:.3f} bits, bound {sh:.5f} (bits may move between groups), {fx / en:.5f} (same rate in each group)", flush=True)
    print(f"K {K} mean of w1 / w2: {np.mean([o[0] for o in out]):.5f} / {np.mean([o[1] for o in out]):.5f}")
