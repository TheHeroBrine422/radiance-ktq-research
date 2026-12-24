#!/usr/bin/env python3
"""judge481.py W480_DATA DIAL_READS OUT.md (VM): judge slice J, dial maps against uniform / M2 / C2 by the rules of PREREG.md, tool calls per source, and the encode luck of the same numbers (U, M2, C2 with a second seed)."""
import glob, json, os, sys
import numpy as np
W, D, om = sys.argv[1:4]; meta = json.load(open(os.path.join(os.path.dirname(D.rstrip("/")), "J-docs.json")))["docs"]; out = open(om, "w"); w = lambda s="": print(s, file=out)
X = {os.path.basename(p)[:-5]: {d["i"]: d["kl_sum"] for d in json.load(open(p))["docs"]} for p in glob.glob(f"{W}/reads/*.json") + glob.glob(f"{D}/D[MT]*.json")}
u = {d["i"]: d["kl_sum"] for d in json.load(open(f"{D}/U-2.5.json"))["docs"]}; assert u == X["U-2.5"], "identity read"
rows = {d["i"]: d["rows"] for d in json.load(open(f"{D}/U-2.5.json"))["docs"]}
cat = lambda i: meta[i]["category"]; src = lambda i: meta[i]["source"]
G = {"text": [i for i in range(len(meta)) if cat(i) not in ("tools", "agentic")], "tool calls": [i for i in range(len(meta)) if cat(i) == "tools"]}
for s in ("hermes-fc", "glaive-fc-v2", "when2call"): G[s] = [i for i in G["tool calls"] if src(i).startswith(s)]
G["glaive + hermes"] = G["hermes-fc"] + G["glaive-fc-v2"]; G["agentic"] = [i for i in range(len(meta)) if cat(i) == "agentic"]
def cmp(a, b, ds):
    x, y = (np.array([X[q][d] for d in ds]) for q in (a, b)); i = np.random.default_rng(467).integers(0, len(ds), (10000, len(ds))); q = np.quantile(x[i].sum(1) / y[i].sum(1), [.025, .975]); l = np.log(x / y); h = np.quantile(np.exp(l[i].mean(1)), [.025, .975])
    return 100 * (x.sum() / y.sum() - 1), 100 * (q - 1), 100 * (np.exp(l.mean()) - 1), 100 * (h - 1), (x < y).mean()
f = lambda c: f"{c[0]:+.1f} [{c[1][0]:+.1f}, {c[1][1]:+.1f}]; {c[2]:+.0f} [{c[3][0]:+.0f}, {c[3][1]:+.0f}]"
w("Documents (scored rows; uniform's KL a row): " + "; ".join(f"{g} {len(d)} ({sum(rows[i] for i in d)}; {sum(u[i] for i in d) / sum(rows[i] for i in d):.4f})" for g, d in G.items()))
def table(t, P):
    w(f"\n### {t}\n\nPooled % [95 %]; typical document % [95 %]\n\n| pair | " + " | ".join(G) + " |\n|---|" + "---|" * len(G)); [w(f"| {a} / {b} | " + " | ".join(f(cmp(a, b, d)) for d in G.values()) + " |") for a, b in P]
table("Dial maps", [("DM-2.5", "U-2.5"), ("DT-2.5", "U-2.5"), ("M2-2.5", "U-2.5"), ("C2-2.5", "U-2.5"), ("DM-2.5", "M2-2.5"), ("DT-2.5", "M2-2.5"), ("DM-2.5", "C2-2.5"), ("DT-2.5", "C2-2.5"), ("DM-2.5", "DT-2.5")])
table("The same map encoded with another seed (= luck)", [("U-2.5-s1", "U-2.5"), ("M2-2.5-s1", "M2-2.5"), ("C2-2.5-s1", "C2-2.5")])
table("Both seeds of M2 and C2 against both seeds of uniform", [("M2-2.5-s1", "U-2.5-s1"), ("M2-2.5", "U-2.5-s1"), ("C2-2.5-s1", "U-2.5-s1")])
table("Every other map of w480 at 2.5", [(a, "U-2.5") for a in sorted(X) if a.endswith("-2.5") and a not in ("U-2.5", "DM-2.5", "DT-2.5", "M2-2.5", "C2-2.5")])
h = G["hermes-fc"]; w("\n### hermes: which documents\n\n| document | rows | share of uniform's hermes KL | DM - U, % of that KL | DT - U | M2 - U | U seed 1 - U | M2 seed 1 - U |\n|---|---|---|---|---|---|---|---|"); T = sum(u[i] for i in h); dl = lambda a, i: 100 * (X[a][i] - u[i]) / T
for i in sorted(h, key=lambda i: -abs(dl("DM-2.5", i)))[:10]: w(f"| {i} | {rows[i]} | {100 * u[i] / T:.1f} % | " + " | ".join(f"{dl(a, i):+.1f}" for a in ("DM-2.5", "DT-2.5", "M2-2.5", "U-2.5-s1", "M2-2.5-s1")) + " |")
w("\nWithout the k documents that move DM most (picked on DM, so only a check of concentration): " + "; ".join(f"k={k}: DM {100 * (sum(X['DM-2.5'][i] for i in r) / sum(u[i] for i in r) - 1):+.1f}, DT {100 * (sum(X['DT-2.5'][i] for i in r) / sum(u[i] for i in r) - 1):+.1f}" for k in (1, 3, 5, 10) for r in [sorted(h, key=lambda i: -abs(dl('DM-2.5', i)))[k:]]))
out.close(); print(open(om).read())
