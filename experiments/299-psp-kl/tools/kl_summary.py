#!/usr/bin/env python3
"""kl_summary.py SCORES_DIR GOLDEN_JC228 GOLDEN_PUBLIC16K OUT.md ARM... -- the KL tables of the report: per arm (name = scores/NAME.json.rows on jc228, NAME-public16k on the public slice):
mean KL, HL ratio + 90 % CI, ratio of means, docs better / worse, on jc228, public16k and pooled (all documents of both slices)."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import kl_read, robust_paired as RP
sd, g1, g2, out, arms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
a1, n1 = kl_read.doc_sums(g1, f"{sd}/base250.json.rows"); a2, n2 = kl_read.doc_sums(g2, f"{sd}/base250-public16k.json.rows")
rows = [f"| arm | jc228: mean KL (base {a1.sum() / n1.sum():.6f}) | HL [90 % CI] | ratio of means | better / worse | public16k: mean KL (base {a2.sum() / n2.sum():.6f}) | HL [90 % CI] | ratio of means | better / worse | pooled 1,227 docs: HL [90 % CI] | better / worse |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for arm in arms:
    b1, _ = kl_read.doc_sums(g1, f"{sd}/{arm}.json.rows"); b2, _ = kl_read.doc_sums(g2, f"{sd}/{arm}-public16k.json.rows")
    c1 = RP.compare(a1, b1, n1, "hl", 0.90, 4000, 0); c2 = RP.compare(a2, b2, n2, "hl", 0.90, 4000, 0)
    a = np.concatenate([a1, a2]); b = np.concatenate([b1, b2]); n = np.concatenate([n1, n2]); cp = RP.compare(a, b, n, "hl", 0.90, 4000, 0)
    f = lambda c: f"{c['ratio']:.4f} [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}]"
    rows.append(f"| {arm} | {b1.sum() / n1.sum():.6f} | {f(c1)} | {c1['ratio_of_means']:.4f} | {c1['guard']['better_docs']} / {c1['guard']['worse_docs']} | {b2.sum() / n2.sum():.6f} | {f(c2)} | {c2['ratio_of_means']:.4f} | {c2['guard']['better_docs']} / {c2['guard']['worse_docs']} | {f(cp)} | {cp['guard']['better_docs']} / {cp['guard']['worse_docs']} |")
open(out, "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
