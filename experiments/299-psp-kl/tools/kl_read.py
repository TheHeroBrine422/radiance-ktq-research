#!/usr/bin/env python3
"""kl_read.py GOLDEN BASE.rows ARM.rows [ARM.rows ...] [--json OUT] -- scored positions only (gen mask): mean KL per read, and per arm the paired per-document read vs BASE:
Hodges-Lehmann ratio + 90 % document-bootstrap CI (robust_paired.compare), ratio of means, documents better / worse, the tail guard. Also the same read on the two
interleaved halves of the documents (even / odd index: a consistency check, not an independent pool)."""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import robust_paired as RP


def doc_sums(golden, rows):
    m = json.load(open(f"{golden}/kld.json")); gen = np.fromfile(f"{golden}/gen.u8", np.uint8).astype(bool)
    K = np.fromfile(rows, np.float32).reshape(-1, 4)
    assert len(K) == m["rows"], (rows, len(K), m["rows"])
    s, n = [], []
    for d in m["docs"]:
        sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[sl]
        s.append(float(K[sl, 0][g].astype(np.float64).sum())); n.append(int(g.sum()))
    return np.array(s), np.array(n)


def main():
    a = sys.argv[1:]; out = None
    if "--json" in a: i = a.index("--json"); out = a[i + 1]; a = a[:i] + a[i + 2:]
    g, base, arms = a[0], a[1], a[2:]
    xa, n = doc_sums(g, base); rep = {"golden": g, "positions": int(n.sum()), "docs": int((n > 0).sum()), "base": base, "base_kl": float(xa.sum() / n.sum()), "arms": {}}
    print(f"base {base}: mean KL {rep['base_kl']:.6f} over {int(n.sum())} scored rows, {int((n > 0).sum())} docs")
    for r in arms:
        xb, nb = doc_sums(g, r); assert (nb == n).all(), r
        c = RP.compare(xa, xb, n, "hl", 0.90, 4000, 0); d = RP.decide(xa, xb, n, 0.0, 0.90, 4000, 0)
        idx = np.arange(len(n)); halves = {}
        for nm, sel in (("even", idx % 2 == 0), ("odd", idx % 2 == 1)):
            h = RP.compare(xa[sel], xb[sel], n[sel], "hl", 0.90, 2000, 0); halves[nm] = {"hl": h["ratio"], "ci90": h["ci"], "rom": h["ratio_of_means"], "docs": int(sel.sum())}
        rep["arms"][r] = {"kl": float(xb.sum() / n.sum()), "hl": c["ratio"], "ci90": c["ci"], "ratio_of_means": c["ratio_of_means"], "rom_ci90": None, "decision": d["decision"], "guard": c["guard"], "tail_guard_fired": d["guard_fired"], "halves": halves}
        # ratio-of-means bootstrap CI (paired, over documents)
        rng = np.random.default_rng(1); bs = []
        for _ in range(4000):
            ii = rng.integers(0, len(n), len(n)); bs.append(xb[ii].sum() / xa[ii].sum())
        rep["arms"][r]["rom_ci90"] = [float(x) for x in np.percentile(bs, [5, 95])]
        print(f"{r}: mean KL {rep['arms'][r]['kl']:.6f}  HL {c['ratio']:.4f} 90% [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}]  ratio of means {c['ratio_of_means']:.4f} 90% [{rep['arms'][r]['rom_ci90'][0]:.4f}, {rep['arms'][r]['rom_ci90'][1]:.4f}]  "
              f"better {c['guard']['better_docs']} worse {c['guard']['worse_docs']}  decision {d['decision']}  halves HL even {halves['even']['hl']:.4f} odd {halves['odd']['hl']:.4f}")
        m = json.load(open(f"{g}/kld.json")); src = np.array([d["source"].split("/")[0] for d in m["docs"]])
        tab = {}
        for sname in sorted(set(src)):
            sel = (src == sname) & (n > 0)
            if sel.sum() >= 15: tab[sname] = {"docs": int(sel.sum()), "rows": int(n[sel].sum()), "base_kl": float(xa[sel].sum() / n[sel].sum()), "ratio_of_means": float(xb[sel].sum() / xa[sel].sum())}
        rep["arms"][r]["by_source"] = tab
        print("   by source (>= 15 docs): " + "  ".join(f"{k} {v['ratio_of_means']:.3f}({v['docs']})" for k, v in tab.items()))
    if out: json.dump(rep, open(out, "w"), indent=1)


if __name__ == "__main__": main()
