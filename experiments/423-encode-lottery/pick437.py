#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""pick437.py READS_DIR OUT.json [--seeds s1,s2] (w437, INDEX #423) -- per-block best-of-N sign picks on the FIT slice only (fit437), from the single-block
swap reads s0b<b><src> (s0 with layers 8b..8b+7 from arm src).  Two rules, fixed before the s2 swaps were read (report, 12-19 ~3:50 PM CT):
  pooled: the arm whose single-block swap has the lowest pooled fit KL (sum kl / sum rows; the brief's rule), s0 if no swap is lower;
  meanlog: the arm whose swap has the lowest mean per-document ln(KL_swap / KL_s0) (each document weighted equally: robust to one fragile document
           such as calib doc 1917, which alone moved the pooled KL of two block swaps by +2.7 / +3.3 %), s0 if no swap is below 0.
Prints and writes {rule: {"picks": {block: arm}, "mix": "LO-HI:ARM ...", "pred": predicted fit change if additive}}; level437.py mix builds the levels."""
import json, os, sys
import numpy as np


def load(rd, n):
    r = json.load(open(f"{rd}/{n}/eval-fit437.json")); return {d["i"]: (d["kl_sum"], d["rows"]) for d in r["docs"] if d["rows"] > 0}


def main():
    rd, out = sys.argv[1], sys.argv[2]
    srcs = sys.argv[sys.argv.index("--seeds") + 1].split(",") if "--seeds" in sys.argv else ["s1", "s2"]
    s0 = load(rd, "s0"); ids = sorted(s0); k0 = sum(s0[i][0] for i in ids)
    res = {"pooled": {"picks": {}, "pred": 0.0}, "meanlog": {"picks": {}, "pred": 0.0}}
    for b in range(8):
        sc = {"pooled": {"s0": 0.0}, "meanlog": {"s0": 0.0}}
        for src in srcs:
            n = f"s0b{b}{src}"
            if not os.path.exists(f"{rd}/{n}/eval-fit437.json"): sys.exit(f"missing read {n}")
            r = load(rd, n)
            sc["pooled"][src] = (sum(r[i][0] for i in ids) - k0) / k0
            sc["meanlog"][src] = float(np.mean([np.log(r[i][0] / s0[i][0]) for i in ids]))
        for rule in res:
            best = min(sc[rule], key=sc[rule].get); res[rule]["picks"][b] = best; res[rule]["pred"] += sc[rule][best]
            res[rule].setdefault("scores", {})[b] = sc[rule]
    for rule in res:
        res[rule]["mix"] = " ".join(f"{8 * b}-{8 * b + 7}:{a}" for b, a in res[rule]["picks"].items() if a != "s0")
        print(rule, res[rule]["picks"], f"additive prediction on fit {100 * res[rule]['pred']:+.2f} %", "| mix:", res[rule]["mix"] or "(s0)")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
