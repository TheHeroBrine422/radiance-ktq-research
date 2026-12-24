#!/usr/bin/env python3
"""predict482.py AGG_A.npz OUT.md (VM): predictions for w482's 2B encodes BEFORE any of them exists.  Share of a tensor in the KL = (its layer's share of F-diag at the bf16 point, root) x (its share of the layer's E_out);
a re-encode at another K multiplies that tensor's error energy by the ratio measured on w446's K 3 dials (inverted for K 2).  Checked against the four known dials first (printed)."""
import json, sys
import numpy as np
from labels481 import boot, rdir, read
z = np.load(sys.argv[1]); ix = np.nonzero(z["part"] == "G")[0]; lay = z["layers"][z["names"].tolist().index("root")][:, ix].sum(1); lay = lay / lay.sum()
M = lambda n: {k: v for k, v in json.load(open(f"{rdir(n)}/metrics.json"))["tensors"].items() if "e_out_real" in v}; R = M("root"); T = {k: (v["layer"], v["family"], v["e_out_real"]) for k, v in R.items()}
L = np.zeros(24); [L.__setitem__(l, L[l] + e) for l, _, e in T.values()]; share = {k: lay[l] * e / L[l] for k, (l, f, e) in T.items()}; rat, out = [], open(sys.argv[2], "w"); D = ("dial-attn-300", "dial-down-300", "dial-gdn-300", "dial-gu-300"); r0 = read("root")[0]
P = lambda s: print(s, file=out)
P("| known dial (K 2.5 -> 3) | this method | real KL | E_out ratio of its tensors |\n|---|---|---|---|")
for n in D:
    m = M(n); ch = [k for k in R if abs(m[k]["e_out_real"] / R[k]["e_out_real"] - 1) > 1e-6]; r = np.array([m[k]["e_out_real"] / R[k]["e_out_real"] for k in ch]); rat += r.tolist(); p = 100 * sum(share[k] * (q - 1) for k, q in zip(ch, r)); y = boot(read(n)[0], r0); P(f"| {n} ({len(ch)} tensors) | {p:+.1f} % | {y[0]:+.1f} ± {y[1]:.1f} % | {np.median(r):.2f} |")
q = float(np.median(rat)); fam = sorted({f for _, f, _ in T.values()}); P(f"\nEnergy ratio used: K 3 = {q:.3f}, K 2 = {1 / q:.3f}. Families: {fam}\n\n| arm | tensors | share of the KL | predicted at K 3 | predicted at K 2 |\n|---|---|---|---|---|")
for n, f in (("d-attnout", lambda l, f: f == "attn_output"), ("d-ssmout", lambda l, f: f == "ssm_out"), ("d-ssmoutL0", lambda l, f: f == "ssm_out" and l == 0), ("d-L0", lambda l, f: l == 0)):
    k = [t for t, (l, g, _) in T.items() if f(l, g)]; s = 100 * sum(share[t] for t in k); P(f"| {n} | {len(k)} | {s:.1f} % | {s * (q - 1):+.1f} % | {s * (1 / q - 1):+.1f} % |")
out.close(); print(open(sys.argv[2]).read())
