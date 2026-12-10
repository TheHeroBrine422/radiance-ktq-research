#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""knap327.py DATA_DIR [--energy energy327.json] (w327, #313) -- keptn's f2s allocation on the 27B at 2.50: a knapsack over the two-sided proxy
`proxy_err_2s` (tr(E^T H_in E H_out) / tr(W^T H_in W H_out), logged by the quantizer before the refit), no probe pass.

Prices (the per-(tensor, K) store of the KTQ-V1 ladder is gone; supervisor decision 12-10, option B): the three uniform levels box2 w309/base/K{2,2.5,3}
(settings 635bac02, the release quantizer) give f2s at K 2 / 2.5 / 3 for all 400 trunk tensors (in/w309-K*-log.jsonl). log2 f2s(t, K):
  K in [2, 3]  piecewise-linear interpolation of the three measured points (exact at them);
  K < 2        log2 f2s(t, 2) + s_lo(fam) (K - 2), s_lo = the family median slope of the 2 -> 2.5 segment;
  K > 3        log2 f2s(t, 3) + s_hi(fam) (K - 3), s_hi = the family median slope of the 2.5 -> 3 segment.
Units = the 336 container weights of map214-2.50.json (ffn_gate_up = gate + up, one K). cost(u, K) = w(u) * sum over the unit's keys of f2s(key, K);
w(u) = the measured output-energy share of the unit's sublayer in its layer (token mixer vs MLP, energy327.json) [norm] or 1 [nonorm].
Bytes: trunk bits = sum numel(u) K(u) (trellis bytes are linear in K; scales / sidecars do not depend on K), budget B* = the shipped 2.50 trunk's;
every arm <= B*. Menu K = 1.25 .. 4.5 in 1/8 steps. Floor (both pre-registered variants): the 16 full-attention layers + layers 0 / 63 keep
K >= shipped K - 0.25. Solver: greedy marginal upgrades (largest cost drop per bit, one 1/8 step at a time) from every unit's lowest allowed K
until no upgrade fits B*: separable, so the existing knap5 (a KLD model with depth compounding, kernel times) does not apply; for convex
per-unit curves (log-linear here) the greedy is optimal up to the last step.
Variants (fixed before any read): F-norm (norm + floor), F-nonorm (nonorm + floor).
Out: DATA_DIR/knap327.json (picks, bits by family / depth vs shipped, extrapolation counts), DATA_DIR/fitcheck327.json, DATA_DIR/<variant>_K.tsv
(key, K, unit) for the changed keys, DATA_DIR/<variant>_full_K.tsv (key, K) for all 400 keys."""
import argparse, heapq, json, math, os, statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--energy", default=None)
a = ap.parse_args()
D = a.data
KS = (2.0, 2.5, 3.0)
P = defaultdict(dict)
for K in KS:
    for l in open(f"{D}/in/w309-K{K:g}-log.jsonl"):
        r = json.loads(l); P[r["key"]][K] = r["proxy_err_2s"]
M = json.load(open(f"{D}/in/map214-2.50.json"))["weights"]
units = sorted(M, key=lambda w: (int(w.split(".")[1]), w))
layer = {u: int(u.split(".")[1]) for u in units}
fam = {u: u.split(".")[2] for u in units}
numel = {u: M[u]["rows"] * M[u]["cols"] for u in units}
ship = {u: M[u]["rate"] for u in units}
keys = {u: M[u]["keys"] for u in units}
FULL = {l for l in range(64) if l % 4 == 3}
FLOOR_L = FULL | {0, 63}
Bstar = sum(numel[u] * ship[u] for u in units)
MENU = [1.25 + 0.125 * i for i in range(int((4.5 - 1.25) / 0.125) + 1)]


def kfam(k): return ".".join(k.split(".")[-2:])


lg = {k: {K: math.log2(v[K]) for K in KS} for k, v in P.items()}
slo = defaultdict(list); shi = defaultdict(list)
for k, v in lg.items(): slo[kfam(k)].append((v[2.5] - v[2.0]) / 0.5); shi[kfam(k)].append((v[3.0] - v[2.5]) / 0.5)
SLO = {f: st.median(x) for f, x in slo.items()}; SHI = {f: st.median(x) for f, x in shi.items()}


def lf(k, K):
    v = lg[k]
    if K < 2.0: return v[2.0] + SLO[kfam(k)] * (K - 2.0)
    if K > 3.0: return v[3.0] + SHI[kfam(k)] * (K - 3.0)
    lo, hi = (2.0, 2.5) if K <= 2.5 else (2.5, 3.0)
    return v[lo] + (v[hi] - v[lo]) * (K - lo) / 0.5


# ------------------------------------------------------------------ fit check (leave one point out, tensors whose shipped K is in [2, 3])
inrange = [k for u in units if 2.0 <= ship[u] <= 3.0 for k in keys[u]]
r25 = [2 ** ((lg[k][2.0] + lg[k][3.0]) / 2 - lg[k][2.5]) - 1 for k in inrange]                     # K2.5 from the K2-K3 chord
r3 = [2 ** (lg[k][2.5] + SLO[kfam(k)] * 0.5 - lg[k][3.0]) - 1 for k in inrange]                    # K3 from K2.5 + the family 2->2.5 slope (0.5 extrapolation)
r3t = [2 ** (lg[k][2.5] + (lg[k][2.5] - lg[k][2.0]) - lg[k][3.0]) - 1 for k in inrange]            # same with the tensor's own slope
def summ(x): x = sorted(abs(v) for v in x); return {"n": len(x), "median_abs": x[len(x) // 2], "p90_abs": x[int(0.9 * len(x))], "max_abs": x[-1]}
fit = {"tensors_shippedK_in_2_3": len(inrange), "loo_K2.5_from_chord": summ(r25), "mean_K2.5_chord_bias": st.mean(r25),
       "K3_from_family_slope": summ(r3), "K3_from_own_slope": summ(r3t), "slope_lo_family": SLO, "slope_hi_family": SHI}
json.dump(fit, open(f"{D}/fitcheck327.json", "w"), indent=1)

E = json.load(open(a.energy))["layers"] if a.energy else None


def weight(u, norm):
    if not norm: return 1.0
    e = E[layer[u]]
    return e["share_mlp"] if fam[u] in ("ffn_gate_up", "ffn_down") else e["share_mix"]


def solve(norm, floor):
    lo = {u: (max(MENU[0], ship[u] - 0.25) if floor and layer[u] in FLOOR_L else MENU[0]) for u in units}
    K = dict(lo); used = sum(numel[u] * K[u] for u in units)
    assert used <= Bstar, "floors exceed the budget"
    c = lambda u, k: weight(u, norm) * sum(2 ** lf(x, k) for x in keys[u])
    h = []
    def push(u):
        if K[u] + 0.125 <= MENU[-1] + 1e-9:
            gain = c(u, K[u]) - c(u, K[u] + 0.125); heapq.heappush(h, (-gain / (numel[u] * 0.125), u))
    for u in units: push(u)
    skipped = []
    while h:
        g, u = heapq.heappop(h)
        if used + numel[u] * 0.125 > Bstar: skipped.append(u); continue
        K[u] += 0.125; used += numel[u] * 0.125; push(u)
    return K, used


def summary(K):
    by = defaultdict(lambda: [0, 0, 0]); dep = defaultdict(lambda: [0, 0, 0])
    for u in units:
        for d, kk in ((by, fam[u]), (dep, f"L{16 * (layer[u] // 16):02d}-{16 * (layer[u] // 16) + 15:02d}")):
            d[kk][0] += numel[u]; d[kk][1] += numel[u] * ship[u]; d[kk][2] += numel[u] * K[u]
    f = lambda d: {k: {"ship_K": round(v[1] / v[0], 4), "arm_K": round(v[2] / v[0], 4), "bits_moved_Gbit": round((v[2] - v[1]) / 1e9, 4)} for k, v in sorted(d.items())}
    return {"family": f(by), "depth": f(dep)}


out = {"Bstar_bits": Bstar, "menu": [MENU[0], MENU[-1], 0.125], "floor_layers": sorted(FLOOR_L), "energy": a.energy, "variants": {}}
ship_cost = {}
for name, norm, floor in (("F-norm", True, True), ("F-nonorm", False, True)):
    if norm and E is None: continue
    K, used = solve(norm, floor)
    cost = lambda KK: sum(weight(u, norm) * sum(2 ** lf(x, KK[u]) for x in keys[u]) for u in units)
    ch = [u for u in units if abs(K[u] - ship[u]) > 1e-9]
    nk_out = sum(len(keys[u]) for u in units if not 2.0 <= K[u] <= 3.0)
    out["variants"][name] = {"norm": norm, "floor": floor, "bits": used, "slack_bits": Bstar - used, "slack_frac": (Bstar - used) / Bstar,
                             "proxy_cost_arm": cost(K), "proxy_cost_shipped": cost(ship), "units_changed": len(ch),
                             "keys_changed": sum(len(keys[u]) for u in ch), "keys_outside_2_3": nk_out,
                             "keys_outside_2_3_shipped": sum(len(keys[u]) for u in units if not 2.0 <= ship[u] <= 3.0),
                             "K_hist": {f"{k:g}": sum(1 for u in units if K[u] == k) for k in MENU if any(K[u] == k for u in units)},
                             "summary": summary(K), "picks": {u: K[u] for u in units}}
    with open(f"{D}/{name}_K.tsv", "w") as f:
        f.write("# key\tK\tunit\tshipped_K (changed units only)\n")
        for u in ch:
            for x in keys[u]: f.write(f"{x}\t{K[u]:g}\t{u}\t{ship[u]:g}\n")
    with open(f"{D}/{name}_full_K.tsv", "w") as f:                       # quantmix327.py's input: every trunk key
        for u in units:
            for x in keys[u]: f.write(f"{x}\t{K[u]:g}\n")
json.dump(out, open(f"{D}/knap327.json", "w"), indent=1)
print(json.dumps(fit, indent=1))
for n, v in out["variants"].items():
    print(n, {k: v[k] for k in ("slack_frac", "proxy_cost_arm", "proxy_cost_shipped", "units_changed", "keys_changed", "keys_outside_2_3", "keys_outside_2_3_shipped")})
    print("  ", v["K_hist"]); print("  fam", {k: (x["ship_K"], x["arm_K"]) for k, x in v["summary"]["family"].items()}); print("  depth", {k: (x["ship_K"], x["arm_K"]) for k, x in v["summary"]["depth"].items()})
