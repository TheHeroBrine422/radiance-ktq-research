#!/usr/bin/env python3
"""w467b: writes probe-arms.json (unit -> K on the K2 / 2.5 / 3 grid, trunk bits = the shipped 2.50 trunk, w308 arms format) for the proposed read:
probe_band (family x depth-quartile means), probe_mix (half band, half unit) and ship_band (the shipped 2.50 map's band means, dithered inside each band by unit order)."""
import json, os, numpy as np, contextlib, io
import probes309 as P
N, U, band = P.N, P.units, None
lay = P.lay; dq = np.array([np.searchsorted([16, 32, 48], l, side="right") for l in lay]); band = np.array([f"{f}-{q}" for f, q in zip(P.fam, dq)]); B = P.arms["Bstar_bits"]; G = np.array([2, 2.5, 3.0])
def A(s):
    k = P.KEEP[s]; b = P.S[s][0][k, 0].sum(); return (3 * P.D[s][:, 0][:, k].sum(1) - .75 * P.D[s][:, 1][:, k].sum(1)) / 9.5625 / b / N
u = (A("j217") + A("jc228")) / 2; g = np.zeros(len(U)); sb = np.zeros(len(U)); ship = P.Kof("ship250")
for q in np.unique(band): i = band == q; g[i] = (u[i] * N[i]).sum() / N[i].sum(); sb[i] = (ship[i] * N[i]).sum() / N[i].sum()
def solve(d):
    d = np.maximum(d, 1e-16); K = np.full(len(U), 2.0)                 # greedy on a convex cost = exact up to the last unit
    st = sorted([(-(3 if k == 0 else .75) * d[i] / .5, i, k) for i in range(len(U)) for k in (0, 1)]); bits = K @ N
    for _, i, k in st:
        if bits + .5 * N[i] <= B and K[i] == G[k]: K[i] += .5; bits += .5 * N[i]
    return K
def dither(t):
    K = np.zeros(len(U)); e = 0.0
    for q in np.unique(band):
        e = 0.0
        for i in np.where(band == q)[0]:
            w = np.clip(t[i], 2, 3) + e / N[i]; K[i] = G[np.argmin(abs(G - w))]; e += (np.clip(t[i], 2, 3) - K[i]) * N[i]
    for i in np.argsort(N):                                            # close the last bits with the smallest units
        r = B - K @ N
        if abs(r) >= .25 * N[i] and 2 <= K[i] + .5 * np.sign(r) <= 3: K[i] += .5 * np.sign(r)
    return K
out = {"probe_band": solve(g), "probe_mix": solve((u + g) / 2), "ship_band": dither(sb)}
sn = P.Kof("snap")
for k, K in out.items(): print(f"- {k}: bits vs shipped {100*((K@N)/B-1):+.3f} %, K2 / 2.5 / 3 units {[int((K==x).sum()) for x in G]}, equal to snap on {np.mean(K==sn):.0%} of units; probe-sum prediction vs uniform (in sample for probe_*) −top3: " + ", ".join(f"{s} {P.pc(P.pred(s,K,P.KEEP[s])[0])} %" for s in P.S) + "; snap " + ", ".join(f"{s} {P.pc(P.pred(s,sn,P.KEEP[s])[0])} %" for s in P.S))
json.dump({"grid": [2.0, 2.5, 3.0], "Bstar_bits": B, "units": U, "arms": {k: dict(zip(U, map(float, K))) for k, K in out.items()}}, open(os.path.join(P.H, "probe-arms.json"), "w"), indent=0)
