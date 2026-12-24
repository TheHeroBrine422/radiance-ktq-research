"""floorbins.py KLDIR -- where all-bf16's gain sits. Tokens are binned by the FLOOR read's KL (native model at 16-token chunks: independent of base and all-bf16, so
no selection effect); documents by their floor KL. Scored positions only, mask as an509.py."""
import json, sys
import numpy as np
K = sys.argv[1]; exec(open(__file__.replace("floorbins.py", "an509.py")).read().split("sys.path.insert")[0].replace("K, OUT = sys.argv[1], sys.argv[2]", "pass"))
L = lambda a: np.fromfile(f"{K}/{a}.n.json.rows", np.float32).reshape(-1, 4)[mask]
F, B, A, G = L("floor16n-n"), L("base"), L("allbf"), L("mix-nogdpin")
f, b, a, g = (x[:, 0].astype(float) for x in (F, B, A, G))
q = np.quantile(f, [0, .5, .9, .99, 1]); gain = (b - a).sum()
print("tokens by floor KL | share of tokens | mean KL floor / base / allbf | allbf / base | mix-nogdpin / base | share of allbf's gain | median base / allbf")
for i, name in enumerate(("lowest 50 %", "50-90 %", "90-99 %", "top 1 %")):
    s = (f >= q[i]) & ((f < q[i + 1]) if i < 3 else (f <= q[4]))
    print(f"{name:12s} | {s.mean():.2f} | {f[s].mean():.6f} {b[s].mean():.6f} {a[s].mean():.6f} | {a[s].sum() / b[s].sum():.3f} | {g[s].sum() / b[s].sum():.3f} | {100 * (b - a)[s].sum() / gain:.0f} % | {np.median(b[s]):.2e} {np.median(a[s]):.2e}")
print("base-floor mean %.5f, base-allbf %.5f" % (b.mean() - f.mean(), gain / len(b)))
dm = doc[mask]; D = lambda x: np.bincount(dm, weights=x, minlength=nd)[use]
fd, bd, ad = D(f), D(b), D(a); r = fd / bd; o = np.argsort(r)
for name, s in zip(("docs: floor/base lowest third", "middle", "highest (near the floor)"), np.array_split(o, 3)):
    print(f"{name}: floor/base {fd[s].sum() / bd[s].sum():.2f}, allbf/base typical(median) {np.median(ad[s] / bd[s]):.3f} pooled {ad[s].sum() / bd[s].sum():.3f}")
for n, x, y in (("top-1 differs from native: floor", F, None), ("base", B, None), ("allbf", A, None)): print(n, f"{100 * (1 - x[:, 3].mean()):.2f} %")
print("\narm | KL sum / base by floor bin (50, 90, 99, 100 %%) | median token ratio | tokens above 1 nat (base %d)" % (b > 1).sum())
for n in ("gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent", "mix-gains", "mix-nogdpin", "allbf"):
    x = L(n)[:, 0].astype(float)
    print(n, "|", " ".join(f"{x[(f >= q[i]) & ((f < q[i + 1]) if i < 3 else (f <= q[4]))].sum() / b[(f >= q[i]) & ((f < q[i + 1]) if i < 3 else (f <= q[4]))].sum():.2f}" for i in range(4)), "|", f"{np.median(x) / np.median(b):.3f}", "|", int((x > 1).sum()))
for n in ("latent", "mix-nogdpin"):
    d = L(n)[:, 0].astype(float) - b; s = d > 1
    print(n, "tokens with KL over base + 1 nat:", int(s.sum()), "holding", f"{d[s].sum():.0f} of {d.sum():.0f}", "in documents:", len(set(dm[s])), "| added KL without them:", f"{d[~s].mean():+.6f}")
