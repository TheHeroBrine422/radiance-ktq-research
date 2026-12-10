#!/usr/bin/env python3
"""feat335.py (box2, CPU) -- w335: per-document features of the LC panel (half A only: lcA.json) vs the arms' harm (ratio arm / shipped on LC-A): tokens, scored turns, scored rows, teacher NLL / entropy, share of scored rows past
token 2048, shipped KL per row; Spearman of log ratio with each feature. Output markdown to stdout; arms = names of /data/q27/w335/reads/<name>/eval-lcA.json given on the command line."""
import sys, json
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/tools/qad/qad181")
import data181 as D
sys.path.insert(0, "/data/q27/w335/code"); import analyze335 as A
G = "/data/q27/pools335/lc/golden"; g = D.Gold(G, "lc", genfile=f"{G}/gen.u8"); idx = json.load(open("/data/q27/w335/halves/lcA.json")); meta = [json.loads(l) for l in open(f"{G}/corpus.meta.jsonl")]
F = {}
for i in idx:
    n = g.ntok(i); j, r = g.scored(i, 0, n); rw = np.asarray(g.rows[r[0]:r[-1] + 1])[r - r[0]]
    F[i] = {"tokens": n, "turns": 1 + int((np.diff(j) > 1).sum()), "rows": len(j), "nll": float(rw[:, 0].mean()), "ent": float(rw[:, 1].mean()), "late": float((j >= 2048).mean()), "src": meta[i].get("cell")}
base = A.load("/data/q27/w335/reads/s0-base2.50/eval-lcA.json")[0]
for i in idx: F[i]["kl_ship"] = base[i][0] / base[i][1]


def rank(x): return np.argsort(np.argsort(x)).astype(float)


def spear(a, b): a, b = rank(a), rank(b); return float(np.corrcoef(a, b)[0, 1])


feats = ["tokens", "turns", "rows", "nll", "ent", "late", "kl_ship"]
print("| arm | " + " | ".join(f"Spearman(log r, {f})" for f in feats) + " |\n|---|" + "---|" * len(feats))
for nm in sys.argv[1:]:
    a = A.load(f"/data/q27/w335/reads/{nm}/eval-lcA.json")[0]; lr = np.array([np.log(a[i][0] / base[i][0]) for i in idx])
    print(f"| {nm} | " + " | ".join(f"{spear(lr, np.array([F[i][f] for i in idx])):+.2f}" for f in feats) + " |")
print("\n| doc | tokens | turns | scored rows | teacher NLL | late share | shipped KL / row | " + " | ".join(sys.argv[1:]) + " |\n|---|---|---|---|---|---|---|" + "---|" * len(sys.argv[1:]))
rs = {nm: A.load(f"/data/q27/w335/reads/{nm}/eval-lcA.json")[0] for nm in sys.argv[1:]}
for i in idx: print(f"| {meta[i]['xg_id']} | {F[i]['tokens']} | {F[i]['turns']} | {F[i]['rows']} | {F[i]['nll']:.2f} | {F[i]['late']:.2f} | {F[i]['kl_ship']:.3f} | " + " | ".join(f"{rs[n][i][0] / base[i][0]:.2f}" for n in sys.argv[1:]) + " |")
