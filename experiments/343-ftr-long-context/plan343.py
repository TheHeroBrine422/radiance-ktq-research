#!/usr/bin/env python3
"""plan343.py (w343) -- the data plan of a run343 long arm without training (CPU, metadata only): items of the legacy mix + --add docs at --cap, the fixed-eval
hold-out as qad220 does it, data181.plan(V, Q) with the --seed order; prints steps to the row budget, the length mix of the trained rows and which docs > 8k / 32k / 64k
fall inside the budget"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad181"))
import data181 as D
ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=262144); ap.add_argument("--V", type=int, default=1); ap.add_argument("--Q", type=int, default=16384)
ap.add_argument("--seed", type=int, default=1000); ap.add_argument("--rows", type=float, default=2e6); ap.add_argument("--add", default="/data/q27/w343/in/add-qad-long.json")
ap.add_argument("--fe-seed", type=int, default=2181); ap.add_argument("--fixed-eval", type=int, default=20000); ap.add_argument("--len", type=int, default=2048)
a = ap.parse_args()
IN = "/data/q27/w214"; chunks = open(f"{IN}/chunks214.txt").read().split()
C = D.Corpus(chunks, a.cap, calib="/data/q27/challenge/golden/calib", pools=f"{IN}/pools214.json", pool="train214", genmask=f"{IN}/genmask")
gc = len(C.g) - 1
if a.add:
    for i in json.load(open(a.add)):
        n = min(a.cap, C.g[gc].ntok(i)); nr = C.g[gc].nrows(i, a.cap)
        if nr >= 16: C.items.append((gc, i, n, nr))
pl = json.load(open(f"{IN}/pools214.json"))["pool"]; cands = [i for i, p in enumerate(pl) if p == "train214"]
rng = np.random.default_rng(a.fe_seed); rng.shuffle(cands); tot = 0; fe = []
for i in cands:
    nr = len(C.g[gc].scored(i, 0, min(a.len, C.g[gc].ntok(i)))[0])
    if nr >= 200: fe.append(i); tot += nr
    if tot >= a.fixed_eval: break
C.items = [x for x in C.items if not (x[0] == gc and x[1] in set(fe))]
order = np.random.default_rng(a.seed).permutation(len(C.items)); steps = D.plan(C.items, order, a.V, a.Q)
big_all = [it for it, x in enumerate(C.items) if x[2] > 32768]
pos = {int(it): int(np.where(order == it)[0][0]) for it in big_all}
print("items > 32k:", [(C.g[C.items[it][0]].name, C.items[it][1], C.items[it][2], C.items[it][3], "order pos", pos[it]) for it in big_all])
rows_tot = 0; seen = {}; k = 0
for k, st in enumerate(steps):
    for segs in st:
        for (it, s, e) in segs:
            g, i, n, nr = C.items[it]; r = len(C.g[g].scored(i, s, e)[0]); rows_tot += r
            seen.setdefault(it, [0, 0]); seen[it][0] = max(seen[it][0], e); seen[it][1] += r
    if rows_tot >= a.rows: break
L = {it: C.items[it][2] for it in seen}
tok = sum(v[0] for v in seen.values())
print(json.dumps({"items": len(C.items), "fixed_eval": len(fe), "plan_steps_total": len(steps), "steps_to_budget": k + 1, "rows": rows_tot, "docs_touched": len(seen),
                  "tokens_touched": tok, "summary": C.summary()}))
for t in (8192, 32768, 65536):
    big = [(C.g[C.items[it][0]].name, C.items[it][1], C.items[it][2], seen[it][0]) for it in seen if C.items[it][2] > t]
    print(f"docs > {t} touched: {len(big)}; tokens beyond {t} trained: {sum(max(0, e - t) for _, _, _, e in big)}; {big[:12] if t >= 32768 else ''}")
if os.environ.get("SEEDSCAN"):
    nr = np.array([x[3] for x in C.items]); ln = np.array([x[2] for x in C.items]); big = ln > 32768; tot_big = nr[big].sum(); tot = nr.sum()
    print(f"rows total {tot}, rows in docs > 32k {tot_big} ({tot_big / tot:.3f})")
    for sd in range(a.seed, a.seed + 200):
        o = np.random.default_rng(sd).permutation(len(C.items)); cum = np.cumsum(nr[o]); kk = int(np.searchsorted(cum, a.rows)) + 1; pre = o[:kk]
        sh = nr[pre][big[pre]].sum() / max(1, nr[pre].sum()); traces = int((ln[pre] > 200000).sum()); n64 = int(((ln[pre] > 60000) & (ln[pre] <= 200000)).sum())
        if traces >= 1 and n64 >= 1 and 0.5 * tot_big / tot <= sh <= 1.5 * tot_big / tot:
            print(f"SEED {sd}: prefix share of rows in docs > 32k {sh:.3f} (corpus {tot_big / tot:.3f}), traces > 200k {traces}, 60k-200k docs {n64}, docs > 32k {int(big[pre].sum())}"); break
if os.environ.get("STEPS"):                                    # w343: which documents a plan's steps train (e.g. STEPS=29,30: the spike-skipped steps)
    for s_ in [int(x) for x in os.environ["STEPS"].split(",")]:
        st = steps[s_ - 1]
        print(f"step {s_}:", [[(C.g[C.items[it][0]].name, C.items[it][1], C.items[it][2], a_, b_) for (it, a_, b_) in segs] for segs in st])
if os.environ.get("FIND"):                                     # w343: the steps that train calib doc FIND (first / last, segments)
    want = int(os.environ["FIND"]); hit = []
    for s_, st in enumerate(steps):
        for sid, segs in enumerate(st):
            for (it, a_, b_) in segs:
                if C.g[C.items[it][0]].name == "calib" and C.items[it][1] == want: hit.append((s_ + 1, sid, a_, b_))
    print(f"calib {want}: {len(hit)} segments, steps {hit[0][0] if hit else None}..{hit[-1][0] if hit else None}")
