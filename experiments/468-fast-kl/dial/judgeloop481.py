#!/usr/bin/env python3
"""judgeloop481.py W480_READS DIAL_READS LOOP_READS J-docs.json J_GOLDEN OUT.md [POSDIR] (VM): PREREG-LOOP.md's judge table on w480's J: each map in two draws of the codes, mean of the two log ratios, 95 % bootstrap over documents (the same resample for both draws); pooled, typical document, documents worse.
POSDIR (pos481.py on ts/Jall.jsonl): the tool-call and agentic columns again with the corrected mask (gen.u8.model, #491)."""
import json, os, sys
import numpy as np
W, D, L, jd, G, om = sys.argv[1:7]; pd = sys.argv[7] if len(sys.argv) > 7 else None; meta = json.load(open(jd))["docs"]; n = len(meta); out = open(om, "w"); w = lambda s="": print(s, file=out)
def rd(p): r = json.load(open(p))["docs"]; v = np.zeros(n); [v.__setitem__(d["i"], d["kl_sum"]) for d in r]; assert len(r) == n and (v > 0).all(); return v
X = {"U": (rd(f"{W}/U-2.5.json"), rd(f"{W}/U-2.5-s1.json")), "loop": (rd(f"{L}/LF-a.json"), rd(f"{L}/LF-b.json")), "DM": (rd(f"{D}/DM-2.5.json"), rd(f"{L}/DM-b.json")), "DT": (rd(f"{D}/DT-2.5.json"), rd(f"{L}/DT-b.json")), "price": (rd(f"{W}/M2-2.5.json"), rd(f"{W}/M2-2.5-s1.json")), "C2": (rd(f"{W}/C2-2.5.json"), rd(f"{W}/C2-2.5-s1.json"))}
c, s = np.array([m["category"] for m in meta]), np.array([m["source"] for m in meta]); st = np.char.startswith; GR = {"text": (c != "tools") & (c != "agentic"), "glaive": st(s, "glaive"), "hermes": st(s, "hermes"), "glaive + hermes": st(s, "glaive") | st(s, "hermes"), "agentic": c == "agentic"}
def cmp(A, B, i):
    r = np.random.default_rng(498); b = i[r.integers(0, len(i), (10000, len(i)))]; pt = [np.log(a[i].sum() / q[i].sum()) for a, q in zip(A, B)]; bs = np.mean([np.log(a[b].sum(1) / q[b].sum(1)) for a, q in zip(A, B)], 0); l = np.mean([np.log(a / q) for a, q in zip(A, B)], 0); p = lambda v: 100 * np.expm1(v)
    return p(np.mean(pt)), p(np.percentile(bs, [2.5, 97.5])), p(np.array(pt)), p(l[i].mean()), p(np.percentile(l[b].mean(1), [2.5, 97.5])), 100 * (l[i] > 0).mean()
def table(X, GR, t):
    w(f"\n## {t}\n\nEach cell: **pooled %** [95 %] (draw a / draw b); typical document % [95 %]; share of documents worse\n\n| pair | " + " | ".join(f"{g} ({int(m.sum())})" for g, m in GR.items()) + " |\n|---|" + "---|" * len(GR))
    for a, b in [("loop", "U"), ("DM", "U"), ("DT", "U"), ("price", "U"), ("C2", "U"), ("loop", "DM"), ("loop", "DT"), ("loop", "price")]:
        if a not in X: continue
        o = []
        for m in GR.values(): q = cmp(X[a], X[b], np.nonzero(m)[0]); o.append(f"**{q[0]:+.1f}** [{q[1][0]:+.1f}, {q[1][1]:+.1f}] ({q[2][0]:+.1f} / {q[2][1]:+.1f}); {q[3]:+.0f} [{q[4][0]:+.0f}, {q[4][1]:+.0f}]; {q[5]:.0f} %")
        w(f"| {a} / {b} | " + " | ".join(o) + " |")
table(X, GR, "Judge slice J, two draws, old mask")
w("\n## Loop against w480's maps that have one draw only (draw a of the loop, text)\n\n| pair | pooled % | typical document % |\n|---|---|---|")
for a in ("M1-2.5", "D1-2.5", "D3-2.5"): v = rd(f"{W}/{a}.json"); q = cmp((X["loop"][0],), (v,), np.nonzero(GR["text"])[0]); w(f"| loop / {a} | {q[0]:+.1f} [{q[1][0]:+.1f}, {q[1][1]:+.1f}] | {q[3]:+.1f} [{q[4][0]:+.1f}, {q[4][1]:+.1f}] |")
if pd:
    I = np.load(f"{pd}/index.npz", allow_pickle=True); g = [d for d in json.load(open(f"{G}/kld.json"))["docs"]]; M = np.fromfile(f"{G}/gen.u8.model", np.uint8); di = np.array([int(x) for x in I["id"]]); doc = di[I["doc"]]; row = np.array([g[d]["row0"] + p - 1 - g[d].get("score_from", 0) for d, p in zip(doc, I["pos"])]); keep = M[row] > 0; Z = {}
    for a, q in (("U", "U"), ("loop", "LF"), ("DM", "DM"), ("DT", "DT"), ("price", "M2")): Z[a] = [[np.bincount(doc, np.load(f"{pd}/{q}-{d}.npz")["kl"].astype(float) * m, n) for d in "ab"] for m in (np.ones(len(doc)), keep)]
    G2 = {k: v for k, v in GR.items() if k != "text"}; w(f"\nCorrected mask: {len(keep) - keep.sum()} of {len(keep)} scored positions go; they hold " + ", ".join(f"{100 * (1 - Z['U'][1][0][m].sum() / Z['U'][0][0][m].sum()):.1f} % of uniform's KL on {k}" for k, m in G2.items()) + f". Largest difference to the stored document sums, old mask: {max(abs(Z[a][0][j][di] / X[a][j][di] - 1).max() for a in Z for j in (0, 1)):.1e}")
    if not os.environ.get("SKIP_OLD"): table({k: v[0] for k, v in Z.items()}, G2, "The same from the per-position reads, old mask (check)")
    table({k: [np.where(np.isin(np.arange(n), di), np.maximum(v[1][j], 1e-9), 1) for j in (0, 1)] for k, v in Z.items()}, G2, "Tool calls and agentic, corrected mask")
out.close(); print(open(om).read())
