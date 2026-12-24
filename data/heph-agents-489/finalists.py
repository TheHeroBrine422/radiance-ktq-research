"""finalists.py SCORES.sqlite ID[:PARENT] ..  |  SCORES.sqlite --seeds ID ..  |  SCORES.sqlite --lowk ID ..   candidates against the root and against their parent, on the fit and the held-out items, from the stored rows
Interval: 95 %, the LAYERS are the sample (weighted mean of 7 layer means, t with 6 degrees of freedom): what another draw of layers would give, not only another draw of experts.  Lead's eyes only: held-out numbers"""
import json
import math
import os
import sqlite3
import sys
import tomllib

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = tomllib.load(open(R + "/config/box2-heph.toml", "rb"))["score"]["family_weights"]; T = 2.447
I = {s: {f"L{g['layer']}e{e}|{K:g}": f for g in d["groups"] for e, f in g["family"].items() for K in d["rates"]} for s, d in ((s, json.load(open(f"{R}/items/heph-{s}.json"))) for s in ("fit", "heldout", "cross", "lowk"))}


def errs(c, cand, split, seed=0): return {i: e for i, e in c.execute("SELECT item, err FROM items WHERE cand=? AND split=? AND seed=?", (cand, split, seed)) if i in I[split]}


def compare(a, b, split):
    """-> (weighted mean ln a / b, half width, {layer: ln}) or None"""
    if set(a) != set(I[split]) or set(b) != set(I[split]): return None
    fam = {}
    for i, f in I[split].items(): fam.setdefault(f, []).append(math.log(a[i] / b[i]))
    L = {}
    for f, v in fam.items(): L.setdefault(f.split(".")[0], []).append((W[f], sum(v) / len(v)))
    w = {k: sum(x for x, _ in v) for k, v in L.items()}; tot = sum(w.values()); m = {k: sum(x * y for x, y in v) / w[k] for k, v in L.items()}; mean = sum(w[k] * m[k] for k in m) / tot; n = len(m)
    return mean, T * math.sqrt(sum((w[k] / tot * (m[k] - mean)) ** 2 for k in m) * n / (n - 1)), m


pc = lambda x: 100 * (math.exp(x) - 1)
show = lambda r: "-" if r is None else f"{pc(r[0]):+.1f} [{pc(r[0] - r[1]):+.1f}, {pc(r[0] + r[1]):+.1f}]"
if __name__ == "__main__":
    c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    if sys.argv[2] == "--seeds":          # code seeds 0 and 1 on the fit items, and their mean
        for i in sys.argv[3:]: r = [compare(errs(c, i, "fit", k), errs(c, "root", "fit", k), "fit") for k in (0, 1)]; m = None if None in r else pc((r[0][0] + r[1][0]) / 2); print(i, "seed 0:", show(r[0]), "seed 1:", show(r[1]), "mean:", "-" if m is None else f"{m:+.2f} %")
        sys.exit()
    if sys.argv[2] == "--lowk":          # the low-rate list, one column a rate
        every = I["lowk"]; Ks = sorted({float(i.split("|")[1]) for i in every}); print("| id | " + " | ".join(f"K {K:g}" for K in Ks) + " |\n|---|" + "---|" * len(Ks))
        for i in sys.argv[3:]:
            out = []
            for K in Ks: I["lowk"] = {x: f for x, f in every.items() if float(x.split("|")[1]) == K}; out.append(show(compare(errs(c, i, "lowk"), errs(c, "root", "lowk"), "lowk")))
            print(f"| {i} | " + " | ".join(out) + " |")
        sys.exit()
    print("| id | fit % [95 %] | held-out % [95 %] | time x | parent | against the parent: fit | held-out |\n|---|---|---|---|---|---|---|"); H = {}
    for x in sys.argv[2:]:
        i, _, p = x.partition(":"); p = p or c.execute("SELECT parent FROM candidates WHERE id=?", (i,)).fetchone()[0]; r = {s: compare(errs(c, i, s), errs(c, "root", s), s) for s in ("fit", "heldout")}; q = {s: compare(errs(c, i, s), errs(c, p, s), s) for s in ("fit", "heldout")}; H[i] = r["heldout"], r["fit"]
        t = c.execute("SELECT json FROM scores WHERE cand=? AND split='fit' AND kind='eval'", (i,)).fetchone(); print(f"| {i} | {show(r['fit'])} | {show(r['heldout'])} | {json.loads(t[0])['geo_time_ratio']:.2f} | {p} | {show(q['fit'])} | {show(q['heldout'])} |")
    Ls = [f"L{k}" for k in (9, 18, 27, 36, 45, 54, 64)]; print("\nheld-out by layer (fit in brackets)\n| id | " + " | ".join(Ls) + " |\n|---|" + "---|" * 7)
    for i, (h, f) in H.items(): print(f"| {i} | " + " | ".join((f"{pc(h[2][k]):+.1f}" if h else "-") + f" ({pc(f[2][k]):+.1f})" for k in Ls) + " |")
