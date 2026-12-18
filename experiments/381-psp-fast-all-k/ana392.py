#!/usr/bin/env python3
"""ana392.py DATA [LABEL_FAST] -- w392 (INDEX #381) tables from DATA/runs/LABEL/TAG/tool.k*.jsonl (exl3v3_tool tensor, several rates a
process): per (tensor, K) the H_in proxy of the record (proxy_record) and proxy_2s for plain / exact psp / the corridor, the ratios
with a 90 % tensor-bootstrap CI of the geometric mean (per K and pooled), psp's gain kept, and quantize seconds (last block of a rate:
the timed one under --warm)."""
import json, sys, os, glob, math, random, collections
D = sys.argv[1]; FAST = sys.argv[2] if len(sys.argv) > 2 else "c512r2"
def load(label):
    out = {}
    for f in glob.glob(f"{D}/runs/{label}/*/tool.k*.jsonl"):
        tag = f.split("/")[-2]; rec = {}
        for l in open(f):
            if not l.startswith("{"): continue
            j = json.loads(l)
            if "proxy_2s" in j: rec[j["K"]] = dict(hin=j["proxy_record"], p2s=j["proxy_2s"], n=j["n"], k=j["k"])
            elif "sec" in j and j["K"] in rec: rec[j["K"]].update(q=j["sec"]["quantize"], v=j["sec"]["viterbi"])
        for K, r in rec.items(): out[(tag, float(K))] = r
    return out
def gm(v): return math.exp(sum(math.log(x) for x in v) / len(v))
def ci(v, B=10000, seed=1):
    if len(v) < 3: return float("nan"), float("nan")
    rnd = random.Random(seed); g = sorted(gm([v[rnd.randrange(len(v))] for _ in v]) for _ in range(B))
    return g[int(0.05 * B)], g[int(0.95 * B)]
P, X, F = load("plain"), load("psp"), load(FAST)
keys = sorted(set(P) & set(F), key=lambda t: (t[1], t[0]))
print(f"## per tensor (H_in proxy of the record; fast = {FAST})")
print("| tensor | K | plain | exact psp | fast | psp / plain | fast / plain | fast / psp | gain kept | q plain s | q fast s | q psp s | fast / plain q | psp / plain q |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
byK = collections.defaultdict(list)
for t in keys:
    p, f, x = P[t], F[t], X.get(t)
    xs = (f"{x['hin']:.5e}", f"{x['hin'] / p['hin']:.4f}", f"{f['hin'] / x['hin']:.4f}", f"{(p['hin'] - f['hin']) / (p['hin'] - x['hin']):.3f}" if x['hin'] < p['hin'] else "—", f"{x['q']:.1f}", f"{x['q'] / p['q']:.1f}") if x else ("—",) * 6
    print(f"| {t[0]} | {t[1]:g} | {p['hin']:.5e} | {xs[0]} | {f['hin']:.5e} | {xs[1]} | {f['hin'] / p['hin']:.4f} | {xs[2]} | {xs[3]} | {p['q']:.2f} | {f['q']:.2f} | {xs[4]} | {f['q'] / p['q']:.2f} | {xs[5]} |")
    byK[t[1]].append((t[0], p, f, x))
print("\n## per K (geometric means over tensors, 90 % tensor-bootstrap CI)")
print("| K | tensors | psp / plain [hin] | fast / plain [hin] | fast / psp [hin] | fast / psp [2s] | below 1 (fast / psp) | gain kept (pooled: sum of drops) | fast / plain q | psp / plain q |")
print("|---|---|---|---|---|---|---|---|---|---|")
pool = dict(fx=[], fx2=[], fp=[], fq=[], xq=[])
for K in sorted(byK):
    L = byK[K]; fp = [f["hin"] / p["hin"] for _, p, f, _ in L]; fq = [f["q"] / p["q"] for _, p, f, _ in L]
    Lx = [(n, p, f, x) for n, p, f, x in L if x]
    fx = [f["hin"] / x["hin"] for _, p, f, x in Lx]; fx2 = [f["p2s"] / x["p2s"] for _, p, f, x in Lx]
    xp = [x["hin"] / p["hin"] for _, p, f, x in Lx]; xq = [x["q"] / p["q"] for _, p, f, x in Lx]
    s = lambda v: (lambda lo, hi: f"{gm(v):.4f} [{lo:.4f}, {hi:.4f}]")(*ci(v)) if v else "—"
    gk = (sum(p["hin"] - f["hin"] for _, p, f, x in Lx) / sum(p["hin"] - x["hin"] for _, p, f, x in Lx)) if Lx else float("nan")
    print(f"| {K:g} | {len(L)} | {s(xp)} | {s(fp)} | {s(fx)} | {s(fx2)} | {sum(v < 1 for v in fx)} / {len(fx)} | {gk:.3f} | x{gm(fq):.2f} | " + (f"x{gm(xq):.1f}" if xq else "—") + " |")
    pool["fx"] += fx; pool["fx2"] += fx2; pool["fp"] += fp; pool["fq"] += fq; pool["xq"] += xq
if pool["fx"]:
    lo, hi = ci(pool["fx"]); print(f"\npooled fast / psp [hin]: {gm(pool['fx']):.4f} [{lo:.4f}, {hi:.4f}] over {len(pool['fx'])} (tensor, K); "
          f"fast / plain quantize x{gm(pool['fq']):.2f}; psp / plain quantize x{gm(pool['xq']):.1f}")
