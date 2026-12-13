#!/usr/bin/env python3
"""radmap369.py RAD OUT.json -- map214-style {container weight: {keys, rate, rows, cols, stacked}} of a released KTQ-V1 .rad from its headers only
(rad2level214's map without decoding / writing the level). Run with tools/qad/qad214 on sys.path."""
import json, sys
from rad214 import Rad
from rad2level214 import trunk_weights, parse_transform, FAM, LP
rad = Rad(sys.argv[1]); m = {}
for w in trunk_weights(rad):
    e = rad.entries[w]; _, blk, fam, _ = w.split("."); _, r, _ = parse_transform(e.transform)
    keys = [f"{LP}.{blk}.{f}" for f in FAM[fam]]
    m[w] = {"keys": keys, "rate": r / 16, "rows": e.shape[0], "cols": e.shape[1], "stacked": fam == "ffn_gate_up"}
json.dump({"rad": sys.argv[1], "weights": m}, open(sys.argv[2], "w"), indent=1)
print(len(m), "weights")
