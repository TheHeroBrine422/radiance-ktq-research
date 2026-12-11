#!/usr/bin/env python3
"""perdoc346.py (w346; VM) -- per-document scored KL sums of a radiance --kld-ref read and paired comparisons.
  perdoc346.py GOLDEN_DIR ROWS A.json            -> {docs:[{i,tokens,rows,kl_sum}]} (ROWS = the read's .rows file, 4 float32 a row, column 0 = KL; scored = gen mask rows)
  perdoc346.py --cmp GOLDEN_DIR BASE.json ARM.json [--label X]  -> paired Hodges-Lehmann ratio ARM / BASE (90 % document-bootstrap CI, lib/robust_paired.py), ratio of means,
     the 12-10 tail rule (ratio >= 1.5 AND per-row KL increase > 0.5 x the pool's median per-document mean KL), absolute change per scored row."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_paired as R


def perdoc(G, rows_path):
    m = json.load(open(f"{G}/kld.json")); gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
    K = np.fromfile(rows_path, np.float32).reshape(-1, 4); assert len(K) == m["rows"], (len(K), m["rows"]); assert np.isfinite(K[:, 0]).all()
    docs = []
    for j, d in enumerate(m["docs"]):
        sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[sl]
        docs.append({"i": j, "tokens": d["tokens"], "rows": int(g.sum()), "kl_sum": float(K[sl, 0][g].astype(np.float64).sum())})
    return docs


def cmp(base, arm, label=""):
    B = {d["i"]: d for d in base}; A = {d["i"]: d for d in arm}; ids = sorted(i for i in B if i in A and B[i]["rows"] > 0)
    a = np.array([B[i]["kl_sum"] for i in ids]); b = np.array([A[i]["kl_sum"] for i in ids]); n = np.array([B[i]["rows"] for i in ids], float)
    c = R.compare(a, b, n); med = float(np.median(a / n)); r = b / a; inc = (b - a) / n
    fire = (r >= 1.5) & (inc > 0.5 * med)
    out = {"label": label, "docs": len(ids), "rows": int(n.sum()), "base_mean_kl": float(a.sum() / n.sum()), "arm_mean_kl": float(b.sum() / n.sum()),
           "abs_change_per_row": float((b.sum() - a.sum()) / n.sum()), "hl": c["ratio"], "hl_ci90": c["ci"], "ratio_of_means": c["ratio_of_means"],
           "docs_better": int((r < 1).sum()), "docs_worse": int((r > 1).sum()), "docs_ge_1p5x": int((r >= 1.5).sum()), "tail_rule_fires": int(fire.sum()),
           "tail_docs": [{"i": ids[k], "ratio": float(r[k]), "abs_per_row": float(inc[k]), "rows": int(n[k])} for k in np.where(fire)[0]][:8],
           "pool_median_doc_mean_kl": med, "worst_ratio_docs": [{"i": ids[k], "ratio": float(r[k]), "abs_per_row": float(inc[k])} for k in np.argsort(-r)[:3]]}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--cmp":
        lab = a[a.index("--label") + 1] if "--label" in a else ""
        print(json.dumps(cmp(json.load(open(a[2]))["docs"], json.load(open(a[3]))["docs"], lab), indent=1))
    else:
        d = perdoc(a[0], a[1]); json.dump({"docs": d}, open(a[2], "w")); rows = sum(x["rows"] for x in d)
        print(f"{len(d)} docs, {rows} scored rows, mean scored KL {sum(x['kl_sum'] for x in d) / rows:.6f}")
