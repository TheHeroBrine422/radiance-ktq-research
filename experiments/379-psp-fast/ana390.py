#!/usr/bin/env python3
"""ana390.py DATA -- tables from the tool outputs copied to DATA/runs/LABEL/TAG/tool.kK.jsonl (w390, INDEX #379).
Per tensor at the shipped K: proxy_2s (two-sided proxy) and proxy_record (H_in proxy of the decoded record) for plain,
exact psp and the fast variants; ratios with a tensor-bootstrap 90 % CI of the geometric mean; encode seconds."""
import json, sys, os, glob, math, random
D = sys.argv[1]
SK = dict(L3q=2.25, L3k=2, L7v=2, L39o=2.25, L10qkv=2, L10z=2, L20out=2.625, L10gate=2.125, L10up=2.125, L10down=2.25, L50down=3, L50gate=2.625, L35q=2.5)
def load(label, tag, K):
    f = f"{D}/runs/{label}/{tag}/tool.k{K}.jsonl"
    if not os.path.exists(f): return None
    L = [json.loads(l) for l in open(f) if l.startswith("{")]
    recs = [l for l in L if "proxy_2s" in l]; secs = [l for l in L if "sec" in l]
    if not recs or not secs: return None
    r = recs[-1]; s = secs[-1]["sec"]   # the last rate block = the timed one when --warm repeats the rate
    return dict(p2s=r["proxy_2s"], hin=r["proxy_record"], q=s["quantize"], v=s["viterbi"], n=r["n"], k=r["k"])
def gm(v): return math.exp(sum(math.log(x) for x in v) / len(v))
def ci(v, B=10000, seed=1):
    rnd = random.Random(seed); g = sorted(gm([v[rnd.randrange(len(v))] for _ in v]) for _ in range(B))
    return g[int(0.05 * B)], g[int(0.95 * B)]
def ratio_table(num, den, metric, tags=SK, Ks=None, title=None):
    rows = []
    for t in tags:
        K = Ks or SK[t]
        a, b = load(num, t, K), load(den, t, K)
        if a and b: rows.append((t, a[metric] / b[metric]))
    if not rows: return
    v = [r for _, r in rows]; lo, hi = ci(v) if len(v) > 2 else (float("nan"),) * 2
    print(f"{title or num + ' / ' + den} [{metric}]: geo {gm(v):.4f} [{lo:.4f}, {hi:.4f}], {sum(x < 1 for x in v)} / {len(v)} below 1, "
          f"min {min(v):.4f} max {max(v):.4f}")
    return dict(rows)
labels = [l for l in ("plain", "psp", "m1", "t512r1", "t512r2", "t256r2", "fast3", "w-plain", "w-fast") if os.path.isdir(f"{D}/runs/{l}")]
print("## per tensor, shipped K (proxy_2s; H_in proxy of the record)")
print("| tensor | K | tiles | " + " | ".join(labels) + " |"); print("|---|---|---|" + "---|" * len(labels))
for t, K in SK.items():
    c = []
    for l in labels:
        r = load(l, t, K); c.append(f"{r['p2s']:.6e} / {r['hin']:.6e}" if r else "—")
    r0 = load("plain", t, K) or load("w-plain", t, K)
    print(f"| {t} | {K} | {r0['n'] * r0['k'] // 256 if r0 else ''} | " + " | ".join(c) + " |")
print("\n## ratios (geometric mean over tensors, 90 % tensor-bootstrap CI)")
for m in ("p2s", "hin"):
    for num, den in (("psp", "plain"), ("t512r2", "plain"), ("t512r2", "psp"), ("t512r1", "psp"), ("t256r2", "psp"), ("m1", "psp"), ("fast3", "psp"), ("w-fast", "psp"), ("w-fast", "w-plain")):
        ratio_table(num, den, m)
print("\n## gain kept: (plain - x) / (plain - psp), per tensor [hin]")
for x in ("t512r2", "t512r1", "t256r2", "m1", "fast3"):
    g = []
    for t, K in SK.items():
        a, b, c = load("plain", t, K), load("psp", t, K), load(x, t, K)
        if a and b and c: g.append((t, (a["hin"] - c["hin"]) / (a["hin"] - b["hin"])))
    if g: print(f"{x}: " + ", ".join(f"{t} {v:.3f}" for t, v in g) + f"; mean {sum(v for _, v in g) / len(g):.3f}, min {min(v for _, v in g):.3f}")
print("\n## encode seconds (tool quantize / of which LDLQ search), shipped K; plain and fast warm, psp not (first rate of the process)")
print("| tensor | K | plain | fast (corridor 512, 2 rounds) | exact psp | fast / plain quantize | fast / plain search | psp / plain quantize | psp / fast search |"); print("|---|---|---|---|---|---|---|---|---|")
R = dict(fq=[], fv=[], pq=[], pf=[])
for t, K in SK.items():
    a, b, c = load("w-plain", t, K), load("w-fast", t, K), load("psp", t, K)
    if not (a and b): continue
    row = f"| {t} | {K} | {a['q']:.2f} / {a['v']:.2f} | {b['q']:.2f} / {b['v']:.2f} | " + (f"{c['q']:.1f} / {c['v']:.1f}" if c else "—")
    row += f" | {b['q'] / a['q']:.2f} | {b['v'] / a['v']:.2f} | " + (f"{c['q'] / a['q']:.1f} | {c['v'] / b['v']:.1f} |" if c else "— | — |")
    print(row); R["fq"].append(b["q"] / a["q"]); R["fv"].append(b["v"] / a["v"])
    if c: R["pq"].append(c["q"] / a["q"]); R["pf"].append(c["v"] / b["v"])
if R["fq"]: print(f"geo: fast / plain quantize x{gm(R['fq']):.2f} (max x{max(R['fq']):.2f}), search x{gm(R['fv']):.2f}; " + (f"psp / plain quantize x{gm(R['pq']):.1f}; psp / fast search x{gm(R['pf']):.1f}" if R["pq"] else ""))
print("\n## other rates (L3k, L39o, L10z)")
print("| tensor | K | psp / plain [hin] | fast / plain [hin] | fast / psp [hin] | fast / psp [2s] | plain q / search s | fast q / search s | psp q / search s |"); print("|---|---|---|---|---|---|---|---|---|")
for K in (2, 3.375, 4):
    for t in ("L3k", "L39o", "L10z"):
        a, b, c = load("w-plain", t, K), load("w-fast", t, K), load("psp", t, K)
        if a and b and c: print(f"| {t} | {K} | {c['hin'] / a['hin']:.4f} | {b['hin'] / a['hin']:.4f} | {b['hin'] / c['hin']:.4f} | {b['p2s'] / c['p2s']:.4f} | {a['q']:.2f} / {a['v']:.2f} | {b['q']:.2f} / {b['v']:.2f} | {c['q']:.1f} / {c['v']:.1f} |")
