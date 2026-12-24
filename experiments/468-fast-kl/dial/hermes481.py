#!/usr/bin/env python3
"""hermes481.py POSDIR CLSDIR OUT.md (VM): part A of PREREG-LOOP.md from pos481.py's files (POSDIR/{base,swap})."""
import json, os, sys
import numpy as np
D, C, om = sys.argv[1:4]; out = open(om, "w"); w = lambda s="": print(s, file=out); NB = 8000
I = np.load(f"{D}/base/index.npz", allow_pickle=True); cls = {}
for s in ("J", "hermes", "glaive", "own"): cls.update({(d["part"], str(d["doc"])): d["cls"] for d in json.load(open(f"{C}/cls-{s}.json"))})
def meta(I): k = [(p, i) for p, i in zip(I["part"].tolist(), I["id"].tolist())]; return np.array([cls[k[d]][p] for d, p in zip(I["doc"], I["pos"])])
c = meta(I); doc, part, src = I["doc"], I["part"], I["source"]; A = {n: np.load(f"{D}/base/{n}.npz") for n in (f"{m}-{d}" for m in ("U", "DM", "DT", "M2", "C2") for d in "ab")}; ND = len(part)
G = {"hermes, fit (53)": [i for i in range(ND) if part[i] == "hermes"], "hermes, J (47)": [i for i in range(ND) if part[i] == "J" and src[i].startswith("hermes")], "glaive, fit (38)": [i for i in range(ND) if part[i] == "glaive"], "glaive, J (18)": [i for i in range(ND) if part[i] == "J" and src[i].startswith("glaive")], "own (49)": [i for i in range(ND) if part[i] == "own"]}
MASK = {"all scored positions": np.ones(len(c), bool), "without the empty think block": c != "think0", "without think block and first decision": ~np.isin(c, ("think0", "first"))}; S = lambda a, m: np.bincount(doc, a["kl"].astype(float) * m, ND); rng = np.random.default_rng(498)
def lr(x, y, ds): i = np.asarray(ds)[rng.integers(0, len(ds), (NB, len(ds)))]; return np.log(x[ds].sum() / y[ds].sum()), np.log(x[i].sum(1) / y[i].sum(1))
pc = lambda v: 100 * (np.exp(v) - 1); f = lambda p, b: f"{pc(p):+.1f} [{pc(np.percentile(b, 2.5)):+.1f}, {pc(np.percentile(b, 97.5)):+.1f}]"
for mn, m in MASK.items():
    X = {n: S(a, m) for n, a in A.items()}; w(f"\n## {mn}: KL against uniform, % (draw a / draw b / mean of both [95 % over documents])\n\n| map | " + " | ".join(G) + " |\n|---|" + "---|" * len(G))
    for q in ("DM", "DT", "M2", "C2"):
        o = []
        for ds in G.values(): st = rng.bit_generator.state; a = lr(X[f"{q}-a"], X["U-a"], ds); rng.bit_generator.state = st; b = lr(X[f"{q}-b"], X["U-b"], ds); o.append(f"{pc(a[0]):+.1f} / {pc(b[0]):+.1f} / **{f((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)}**")
        w(f"| {q} | " + " | ".join(o) + " |")
    w("| luck: draw b / draw a of uniform, DM, DT, M2, C2 | " + " | ".join(" ".join(f"{pc(np.log(X[f'{q}-b'][ds].sum() / X[f'{q}-a'][ds].sum())):+.0f}" for q in ("U", "DM", "DT", "M2", "C2")) for ds in G.values()) + " |"); w("| sd of one draw, % (from those five pairs) | " + " | ".join(f"{100 * np.sqrt(np.mean([np.log(X[f'{q}-b'][ds].sum() / X[f'{q}-a'][ds].sum()) ** 2 for q in ('U', 'DM', 'DT', 'M2', 'C2')]) / 2):.0f}" for ds in G.values()) + " |")
for g, ds in G.items():
    on = np.isin(doc, ds); K = list(dict.fromkeys(["think0", "first", "markup", "name", "argname", "argval", "think", "text", "end"])); t = A["U-a"]["kl"][on].sum(); w(f"\n## Where the KL sits: {g}\n\n| class | positions | share of uniform's KL, a / b % | KL a position, a | change in points of uniform's KL: DM a / b | DT a / b | M2 a / b | uniform's own redraw | top-1 = teacher's, U a / DM a / DT a / M2 a % |\n|---|---|---|---|---|---|---|---|---|")
    for k in K:
        m = on & (c == k)
        if not m.any(): continue
        q = lambda n: A[n]["kl"][m].astype(float).sum(); tb = A["U-b"]["kl"][on].sum(); w(f"| {k} | {m.sum()} | {100 * q('U-a') / t:.0f} / {100 * q('U-b') / tb:.0f} | {q('U-a') / m.sum():.3f} | " + " | ".join(f"{100 * (q(f'{x}-a') - q('U-a')) / t:+.1f} / {100 * (q(f'{x}-b') - q('U-b')) / tb:+.1f}" for x in ("DM", "DT", "M2")) + f" | {100 * (q('U-b') - q('U-a')) / t:+.1f} | " + " / ".join(f"{100 * A[n]['same'][m].mean():.0f}" for n in ("U-a", "DM-a", "DT-a", "M2-a")) + " |")
if os.path.isdir(f"{D}/swap"):
    I2 = np.load(f"{D}/swap/index.npz", allow_pickle=True); c2, d2, p2 = meta(I2), I2["doc"], I2["part"]; n2 = len(p2); key = {(a, b): i for i, (a, b) in enumerate(zip(part.tolist(), I["id"].tolist()))}; mp = np.array([key[(a, b)] for a, b in zip(p2.tolist(), I2["id"].tolist())])
    for mn, m1, m2 in (("all scored positions", MASK["all scored positions"], np.ones(len(c2), bool)), ("without think block and first decision", MASK["without think block and first decision"], ~np.isin(c2, ("think0", "first")))):
        w(f"\n## One family back to K 2.5: change of KL against the full map, % ({mn}; draw a / b / mean [95 %])\n\n| map, family back | hermes, fit | glaive, fit |\n|---|---|---|")
        for q in ("DM", "DT"):
            for g in ("attention", "down", "gate-up", "gdn-out", "gdn-in"):
                o = []
                for s in ("hermes", "glaive"):
                    ds = np.nonzero(p2 == s)[0]; r = []; st = rng.bit_generator.state
                    for d in "ab": rng.bit_generator.state = st; r.append(lr(np.bincount(d2, np.load(f"{D}/swap/{q}-{d}.{g}.npz")["kl"].astype(float) * m2, n2), S(A[f"{q}-{d}"], m1)[mp], ds))
                    o.append(f"{pc(r[0][0]):+.1f} / {pc(r[1][0]):+.1f} / **{f((r[0][0] + r[1][0]) / 2, (r[0][1] + r[1][1]) / 2)}**")
                w(f"| {q}, {g} | " + " | ".join(o) + " |")
out.close(); print(open(om).read())
