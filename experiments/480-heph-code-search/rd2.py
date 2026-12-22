exec(open("rd.py").read().split("for K in (3, 3.25, 3.5):")[0])
pos = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); u = {}
for a in pos:
    for s in (1, -1): u[s * a + 0.] = u.get(s * a + 0., 0) + 1 / 16
A = np.array(sorted(u)); QU = np.array([u[a] for a in A])
def fixq(p, a, lam, q):
    d = (a[:, None] - A[None]) ** 2; t = np.exp(-lam * d) * q; Z = t.sum(1, keepdims=True); t /= Z; return float(p @ np.where(t > 0, t * np.log2(np.maximum(t, 1e-300) / q), 0).sum(1)), float(p @ (t * d).sum(1)), q
print("levels", A)
for K in (3, 3.25, 3.5):
    r = []
    for m, (z, w) in G.items():
        tot = z.size; en = float((z * z * w).sum() / tot); v = [0., 0.]; qs = 0
        for c in np.unique(w):
            y = z[w == c]; f = len(y) / tot; a, n = np.unique(y, return_counts=True); p = n / n.sum()
            if len(y) < 5000: continue
            b = solve(lambda l: ba(p, a, l), K); v[0] += f * c * b[1]; v[1] += f * c * solve(lambda l: fixq(p, a, l, QU), K)[1]
            if c == 1: qs = b[2]
        r.append([x / en for x in v]); print(f"K {K} {m}: free value use {r[-1][0]:.5f}, all 16 codes equally often {r[-1][1]:.5f}; best use of |v| 0 .5 1 1.5 2 3 4 6 at full scale:", " ".join(f"{sum(qs[i] for i in range(len(A)) if abs(A[i]) == a):.3f}" for a in pos), "| the weights themselves:", " ".join(f"{(np.abs(z[w == 1]) == a).mean():.3f}" for a in pos), flush=True)
    print(f"K {K} mean {np.mean([x[0] for x in r]):.5f} {np.mean([x[1] for x in r]):.5f}")
