#!/usr/bin/env python3
"""armsj481.py (box2, no card): J's tool-call (glaive + hermes) and agentic documents with J's own mask, and the ten arms of the loop's judge table per scored position (pos481.py) -> ts/Jall.jsonl, ts/arms-judge.json.  Only to put the corrected mask (gen.u8.model, #491) on reads that exist as document sums: no new map, no new choice."""
import json
import numpy as np
G = "/hero/q27/w480/data/J"; W = "/hero/q27/w480/levels"; m = json.load(open(f"{G}/kld.json"))["docs"]; T, M = np.fromfile(f"{G}/tokens.i32", np.int32), np.fromfile(f"{G}/gen.u8", np.uint8); o = n = 0
with open("ts/Jall.jsonl", "w") as f:
    for i, d in enumerate(m):
        t = T[o:o + d["tokens"]]; o += len(t); s = d["source"]; part = "J" if s.startswith(("hermes", "glaive")) else "Jagent" if s.startswith(("swe", "nemotron", "openhands")) else None
        if part is None: continue
        g = np.zeros(len(t), int); fr = d.get("score_from", 0); g[1 + fr:] = M[d["row0"]:d["row0"] + len(t) - 1 - fr]; f.write(json.dumps({"part": part, "doc": i, "source": s, "tokens": t.tolist(), "gen": g.tolist()}) + "\n"); n += 1
base = json.load(open("ts/arms-base.json")); un = json.load(open("eq/price.json"))["units"]; mx = json.load(open("eq/mixes.json"))["maps"]["L3"]; s1 = json.load(open(f"{W}/../maps/final480.json"))["maps"]
def src(b): return {k: (next((f"{W}/{a}-s1" for a in ("U-2.5", "M2-2.5", "C2-2.5") if s1[a][u["name"]] == mx[u["name"]]), None) if b else None) or f"{W}/K{mx[u['name']]:g}" for u in un for k in u["keys"]}
json.dump([{"name": "LF-a", "src": src(0)}, {"name": "LF-b", "src": src(1)}] + [a for a in base if a["name"][0] != "C"], open("ts/arms-judge.json", "w")); print(n, "documents")
