#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fam323.py (w323) -- the FTR tensors of the break queue: w316's fam316 families (tag = family + layer, e.g. down30, out44, o43) at any layer of the right type, for a shipped size.
Layer types come from the model config (`layer_types`: full_attention at l % 4 == 3, linear_attention (GDN) elsewhere); a tag on the wrong type raises.
  arm(tag, size)          one tensor's keys / container / shipped K (map214 of the size) / post pass (fam316's)
  check(tag)              the layer-type check
  keys(tags), regex(tags) the freed keys and the --train-tensors regex of a set of tags (joint arms)"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "316-ftr-family"),):
    if os.path.exists(os.path.join(p, "fam316.py")): sys.path.insert(0, p)
import fam316

MODEL = "/data/q27/models/qwen38-27b-bf16"
ATTN = {"q", "k", "v", "o"}; GDN = {"qkv", "out"}
_LT = []


def layer_types():
    if not _LT:
        c = json.load(open(f"{MODEL}/config.json")); _LT.extend((c.get("text_config") or c)["layer_types"])
    return _LT


def split(tag):
    fam = tag.rstrip("0123456789"); return fam, int(tag[len(fam):])


def check(tag):
    fam, l = split(tag); t = layer_types()[l]
    if fam in ATTN: assert t == "full_attention", f"{tag}: layer {l} is {t}"
    if fam in GDN: assert t == "linear_attention", f"{tag}: layer {l} is {t}"
    return tag


def mapp(size): return f"/data/q27/w214/lv/{size}/map214.json"


def arm(tag, size="2.50"):
    check(tag); return fam316.arm(tag, mapp(size))


def keys(tags, size="2.50"): return [k for t in tags for k in arm(t, size)["keys"]]


def regex(tags):
    parts = []
    for t in tags:
        fam, l = split(t); sufs = fam316.FAMILIES[fam][0]
        parts.append(r"layers\.%d\.(%s):m$" % (l, "|".join(s.replace(".", r"\.") for s in sufs)))
    return "|".join(f"({p})" for p in parts) if len(parts) > 1 else parts[0]


if __name__ == "__main__":
    for t in sys.argv[1:]: print(json.dumps(arm(t)))
