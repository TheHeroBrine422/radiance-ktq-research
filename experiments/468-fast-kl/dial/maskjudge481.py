#!/usr/bin/env python3
"""maskjudge481.py POSDIR J_GOLDEN (VM): the first 2B loop's tool-call and agentic columns with the old and the corrected mask (gen.u8.model, #491), typical document (typical.py), two draws, from pos481.py's per-position reads (labq w498-judgemask).  Cell: HL % [95 %] / pooled % / excess mass %."""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval")
from typical import stat  # noqa: E402
D, G = sys.argv[1:3]; I = dict(np.load(f"{D}/index.npz", allow_pickle=True)); g = json.load(open(f"{G}/kld.json"))["docs"]; M = np.fromfile(f"{G}/gen.u8.model", np.uint8); di = np.array([int(x) for x in I["id"]]); doc = I["doc"]; n = len(di); keep = M[np.array([g[di[d]]["row0"] + p - 1 - g[di[d]].get("score_from", 0) for d, p in zip(doc, I["pos"])])] > 0; s = I["source"].astype(str)
GR = {"glaive": np.char.startswith(s, "glaive"), "hermes": np.char.startswith(s, "hermes"), "agentic": I["part"] == "Jagent"}; X = {(a, d): [np.bincount(doc, np.load(f"{D}/{a}-{d}.npz")["kl"].astype(float) * m, n) for m in (np.ones(len(doc)), keep)] for a in ("U", "LF", "DM", "DT", "M2") for d in "ab"}; nm = {"LF": "loop", "U": "uniform", "M2": "price"}
print(f"{(~keep).sum()} of {len(keep)} scored positions go with the corrected mask")
for t, m in (("old mask", 0), ("corrected mask", 1)):
    print(f"\n| {t} | " + " | ".join(f"{k} ({v.sum()})" for k, v in GR.items()) + " |\n|---|---|---|---|")
    for a, b in (("LF", "U"), ("DM", "U"), ("DT", "U"), ("M2", "U"), ("LF", "DM"), ("LF", "DT"), ("LF", "M2")): q = [stat([X[a, d][m][v] for d in "ab"], [X[b, d][m][v] for d in "ab"], boots=4000) for v in GR.values()]; print(f"| {nm.get(a, a)} / {nm.get(b, b)} | " + " | ".join(f"{x['hl']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] / {x['pooled']:+.1f} / {x['excess']:.1f}" for x in q) + " |")
