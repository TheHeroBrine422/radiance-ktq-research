#!/usr/bin/env python3
"""mask491.py [--tokenizer DIR] GOLDEN... [--write]  (box2, CPU): gen.u8 minus the template-written tokens -> GOLDEN/gen.u8.model (the old mask stays); prints what changes."""
import collections, json, os, sys
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from packs import generation_prefixes, template_written  # noqa: E402

args = sys.argv[1:]
tokdir = "/data/q27/models/qwen38-27b-bf16"
if args[0] == "--tokenizer": tokdir, args = args[1], args[2:]
on, off = generation_prefixes(AutoTokenizer.from_pretrained(tokdir))
write = "--write" in args
for g in [a for a in args if a != "--write"]:
    m = json.load(open(f"{g}/kld.json")); tok = np.memmap(f"{g}/tokens.i32", np.int32, "r")
    old = np.fromfile(f"{g}/gen.u8", np.uint8); new = old.copy(); at = 0; n = collections.Counter()
    for d in m["docs"]:
        ids = tok[at:at + d["tokens"]]; at += d["tokens"]
        j = np.arange(d["score_from"], d["tokens"] - 1); r = d["row0"] + j - d["score_from"]
        if not (ids == on[0]).any(): continue
        w = np.asarray(template_written(ids.tolist(), on, off))
        drop = w[j + 1] & (old[r] > 0)
        new[r[drop]] = 0
        n["chat docs"] += 1; n["docs changed"] += bool(drop.any()); n["rows dropped"] += int(drop.sum())
        src = d.get("source", d.get("category", "?")); tool = src.split("/")[0] in ("glaive-fc-v2", "hermes-fc", "when2call") or d.get("category") == "tools"
        n["tool rows dropped"] += int(drop.sum()) if tool else 0; n["tool rows"] += int((old[r] > 0).sum()) if tool else 0
    print(g, f"docs {len(m['docs'])} scored {int((old > 0).sum())} ->  {int((new > 0).sum())}", dict(n))
    if write:
        new.tofile(f"{g}/gen.u8.model.part"); os.replace(f"{g}/gen.u8.model.part", f"{g}/gen.u8.model")
