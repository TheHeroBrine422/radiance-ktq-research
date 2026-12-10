#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze335.py -- w335 paired reads (robust_paired.py: HL ratio + 90 % document bootstrap CI + the #274 tail guard) on per-document eval json files (ev323 / ev335: docs = [{i, tokens, rows, kl_sum}]).
  analyze335.py pair NAME_B=PATH_B NAME_A=PATH_A [...]  : B / A on the common documents
Used as a library by the report tables (tables335.py). Reads only the files named on the command line; callers must pass half-A (F-CX / F-XC) or LC files, never a half B of F-CX / F-XC / F-OOD."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_paired as R


def load(p):
    d = json.load(open(p)); return {x["i"]: (x["kl_sum"], x["rows"]) for x in d["docs"] if x["rows"] > 0}, d


def pair(pb, pa, reps=4000, seed=0):
    b, db = load(pb); a, da = load(pa); ids = sorted(set(a) & set(b)); A = np.array([a[i][0] for i in ids]); B = np.array([b[i][0] for i in ids]); N = np.array([a[i][1] for i in ids], float)
    c = R.compare(A, B, N, "hl", 0.90, reps, seed); fired, g = R.tail_guard(A, B)
    return {"docs": len(ids), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "guard_fired": fired, "guard": g, "kl_a": float(A.sum() / N.sum()), "kl_b": float(B.sum() / N.sum()),
            "blow1.5": c["guard"]["blow_gt1.5"], "blow2": c["guard"]["blow_gt2"], "worse": c["guard"]["worse_docs"], "better": c["guard"]["better_docs"], "ids": ids, "ratios": (B / A).tolist()}


def fmt(r): return f"HL {r['hl']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | rom {r['rom']:.3f} | docs {r['docs']} (worse {r['worse']}, better {r['better']}; >1.5x {r['blow1.5']}, >2x {r['blow2']}) | guard {'FIRED' if r['guard_fired'] else 'ok'}"


if __name__ == "__main__":
    args = [x.split("=", 1) for x in sys.argv[2:]]
    (nb, pb), (na, pa) = args[0], args[1]
    r = pair(pb, pa); print(f"{nb} / {na}: {fmt(r)}")
