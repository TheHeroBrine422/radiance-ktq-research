#!/usr/bin/env python3
"""class481.py DOCS.jsonl[,..] OUT.json (box2, CPU): token class (w506's classify491.py, INDEX #491) of every scored token: per document {pos: class}, stored as a list aligned with `gen` ("" = not scored).  "think0" = token of an EMPTY think block."""
import json, sys
from transformers import AutoTokenizer
from classify491 import assistant_turns, classify_turn
tk = AutoTokenizer.from_pretrained("/data/w436/model"); S, E = (tk.convert_tokens_to_ids(x) for x in ("<|im_start|>", "<|im_end|>")); H = tk.encode("assistant\n", add_special_tokens=False); out = []
for f in sys.argv[1].split(","):
    for l in open(f):
        d = json.loads(l); t, c = d["tokens"], [""] * len(d["tokens"])
        for a, b in assistant_turns(t, S, E, H):
            for j, k in zip(range(a, b), classify_turn([tk.decode([x]) for x in t[a:b]])): c[j] = k if d["gen"][j] else ""
        for j, (g, g2) in enumerate(zip(d["gen"], d["gen2"])): c[j] = "think0" if g and not g2 else c[j] or ("other" if g else "")
        out.append({"part": d["part"], "doc": d["doc"], "source": d["source"], "cls": c})
json.dump(out, open(sys.argv[2], "w")); import collections; print(collections.Counter(x for d in out for x in d["cls"] if x))
