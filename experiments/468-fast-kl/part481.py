#!/usr/bin/env python3
"""part481.py PARTIAL_DIR (VM): partial real KL (R of PREREG.md): sum of the parts against the whole, paired document bootstrap; seconds."""
import json, os, sys
import numpy as np
D = sys.argv[1]; rd = lambda n: json.load(open(f"{D}/{n}.json")); r0 = rd("root"); k0 = np.array(r0["kl_sum"]); rng = np.random.default_rng(481); ix = rng.integers(0, len(k0), (4000, len(k0)))
names = sorted({f[:-5].rsplit(".", 1)[0] for f in os.listdir(D) if f != "root.json"}); K = lambda n: np.array(rd(n)["kl_sum"]) - k0; b = lambda v: 100 * v[ix].sum(1) / k0[ix].sum(1); P = lambda v: 100 * v.sum() / k0.sum()
print("| level | part | KL change % | swap s | read s |\n|---|---|---|---|---|")
for n in names:
    for p in ("whole", "L0-8", "L8-16", "L16-24", "mix", "mlp"):
        if os.path.exists(f"{D}/{n}.{p}.json"): j = rd(f"{n}.{p}"); v = K(f"{n}.{p}"); print(f"| {n} | {p} | {P(v):+.2f} ± {b(v).std():.2f} | {j['swap_s']:.0f} | {j['read_s']:.0f} |")
print("\n| level | split | sum of parts | whole | sum - whole | in SE |\n|---|---|---|---|---|---|")
for n in names:
    for t, ps in (("depth thirds", ("L0-8", "L8-16", "L16-24")), ("mixer / MLP", ("mix", "mlp"))):
        if all(os.path.exists(f"{D}/{n}.{p}.json") for p in ps): s = sum(K(f"{n}.{p}") for p in ps); w = K(f"{n}.whole"); d = s - w; print(f"| {n} | {t} | {P(s):+.2f} | {P(w):+.2f} | {P(d):+.2f} ± {b(d).std():.2f} | {P(d) / b(d).std():+.1f} |")
for p in ("whole", "L0-8", "L8-16", "L16-24"): v = [P(K(f"p0120-s{j}.{p}")) for j in (1, 2, 3)]; print(f"\np0120 over 3 seeds, {p}: {np.round(v, 2).tolist()}, sd {np.std(v, ddof=1):.2f}")
