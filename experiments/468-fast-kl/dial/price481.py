#!/usr/bin/env python3
"""price481.py OUT.json (box2, CPU; reads w480's store, writes only OUT) -- what `ktquant price`'s own KL reads say each unit costs at uniform K 2.5, for comparison with the dial.
damage480.py's model (KL = (sum d_i r(K_i))^g, d_i = band multiplier x weight count: no output statistic, no measured error) fitted on M's three rounds (90 reads, probe-A/B/C) and on MC's round (30 reads, other documents, other center).
r = measured rate curve: geometric mean over the 150 tensors of proxy_2s(K) / proxy_2s(2.5) from the encode logs.  Also bytes of every stored map against uniform."""
import json, math, sys
import numpy as np
W = "/hero/q27/w480"; sys.path[:0] = [f"{W}/tools/price", f"{W}/code"]
import os; os.environ["PRICE_DIR"] = f"{W}/tools/price"
import damage480 as D  # noqa: E402
KS = [1.5, 2, 2.5, 3, 3.5, 4]; log = {K: {r["key"]: r for r in json.load(open(f"{W}/stats/log-K{K:g}.json"))} for K in KS}; curve = {K: math.exp(np.mean([math.log(log[K][k]["proxy_2s"] / log[2.5][k]["proxy_2s"]) for k in log[2.5]])) for K in KS}
print("rate curve", {k: round(v, 4) for k, v in curve.items()}); out = {"curve": {f"{k:g}": v for k, v in curve.items()}, "damage": {}}
for lab, st, rounds in (("M", f"{W}/state/M", [0, 1, 2]), ("MC", f"{W}/state/MC", [0])):
    un, K, C, y, om, ho = D.load(st, rounds); P = np.array([u["numel"] for u in un], float); n = np.arange(len(y)); best = None
    for s in (.15, .3, .6, 1.2, 2.4):
        e = []
        for i in n: d, g = D.fit(un, K, C, y, P, curve, s, n[n != i]); e.append(D.pred(K[i:i + 1], C[i:i + 1], d, g, curve)[0] - y[i])
        l = float(np.sqrt(np.mean(np.square(e)))); best = min(best or (9, 0), (l, s))
    d, g = D.fit(un, K, C, y, P, curve, best[1], n); out["damage"][lab] = {u["name"]: float(v) for u, v in zip(un, d)}; print(lab, len(y), "mixes, leave-one-out", best, "g", round(float(g), 2), "quarters", [round(100 * float(sum(v for u, v in zip(un, d) if u["layer"] // 6 == q)), 1) for q in range(4)])
out["units"] = un; rk = lambda v: np.argsort(np.argsort(v)); bands = sorted({u["band"] for u in un}); B = lambda lab: np.array([sum(out["damage"][lab][u["name"]] for u in un if u["band"] == b) / sum(u["numel"] for u in un if u["band"] == b) for b in bands]); out["bands"] = bands
print("damage per weight, 24 bands: rank correlation of the two independent sets of reads", round(float(np.corrcoef(rk(B("M")), rk(B("MC")))[0, 1]), 2)); m = json.load(open(f"{W}/maps/final480.json"))["maps"]; tb = lambda x: sum(u["numel"] * x[u["name"]] for u in un) / 8
for a in ("U-2.5", "M2-2.5", "C2-2.5", "D3-2.5"): print(a, "trunk bytes", int(tb(m[a])), f"{tb(m[a]) / tb(m['U-2.5']) - 1:+.4%}")
json.dump(out, open(sys.argv[1], "w"))
