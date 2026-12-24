#!/usr/bin/env python3
"""toolset481.py OUT HERMES_FIT1.jsonl (box2, CPU): tool-call / agentic documents for the hermes question and the equalizing loop (2B).
  hermes   the dial's 18 + the pack hermes-fit1 (35, role fit, w506's registry)
  glaive   the dial's 39
  own      57 tool documents of golden-jt2: the answer was written by our near-lossless 27B (w230), only that turn is scored
  agentic  the dial's 8 + the 13 turns of golden-jt1 that fit 8,192 tokens (written by the same 27B)
  J        w480's judge slice, glaive + hermes only (65): for DESCRIBING its hermes loss; never priced on
when2call is not used: its documents hold no call where our model would call (w506).
`gen` = scored tokens; `gen2` = the same without the tokens of an EMPTY think block (the chat template writes those, not the model).  OUT/<set>.jsonl"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, "/data/w400/vjp")
from ktquant_vjp import genmask as gm
from transformers import AutoTokenizer
out = sys.argv[1]; os.makedirs(out, exist_ok=True); tk = AutoTokenizer.from_pretrained("/data/w436/model"); ids = gm.special_ids(tk); S = collections.defaultdict(list)
def add(s, doc, source, t, g): S[s].append({"part": s, "doc": doc, "source": source, "category": "agentic" if s == "agentic" else "tools", "tokens": [int(x) for x in t], "gen": [int(x) for x in g]})
for l in open("/hero/q27/w481/dial/tools.jsonl"):
    d = json.loads(l); s = {"h": "hermes", "g": "glaive", "w": None}[d["source"][0]]; s and add(s, d["doc"], d["source"], d["tokens"], d["gen"])
for l in open(sys.argv[2]):
    d = json.loads(l); t = np.asarray(tk.encode(d["prompt"], add_special_tokens=False), np.int32)[:4096]; add("hermes", d["id"], d["source"], t, gm.doc_gen(t, *ids))
for l in open("/hero/q27/w481/dial/agentic.jsonl"): d = json.loads(l); add("agentic", d["doc"], d["source"], d["tokens"], d["gen"])
def gold(p):
    m = json.load(open(f"{p}/kld.json"))["docs"]; T, G = np.fromfile(f"{p}/tokens.i32", np.int32), np.fromfile(f"{p}/gen.u8", np.uint8); o = 0
    for i, d in enumerate(m): t = T[o:o + d["tokens"]]; g = np.zeros(len(t), np.uint8); f = d.get("score_from", 0); g[1 + f:] = G[d["row0"]:d["row0"] + len(t) - 1 - f]; o += d["tokens"]; yield i, d, t, g
bad = 0
for n, s, ok in (("jt2", "own", lambda d: "tools" in d["source"]), ("jt1", "agentic", lambda d: d["tokens"] <= 8192)):
    for i, d, t, g in gold(f"/hero/q27/queue/slices/golden-{n}"):
        if ok(d): bad += tk.encode(tk.decode(t.tolist()), add_special_tokens=False) != t.tolist(); add(s, f"{n}:{i}", d["source"], t, g)
for i, d, t, g in gold("/hero/q27/w480/data/J"):
    if d["source"].startswith(("hermes", "glaive")): add("J", i, d["source"], t, g)
E1 = tk.encode("<think>\n\n</think>\n\n", add_special_tokens=False); print("27B-tokenized documents whose text the 2B's tokenizer splits otherwise:", bad, "; empty think block =", E1, [tk.decode([x]) for x in E1])
for s, D in S.items():
    e = 0
    for d in D:
        t, g = d["tokens"], list(d["gen"])
        for j in range(len(t) - len(E1) + 1):
            if t[j:j + len(E1)] == E1: e += sum(g[j:j + len(E1)]); g[j:j + len(E1)] = [0] * len(E1)
        d["gen2"] = g
    open(f"{out}/{s}.jsonl", "w").writelines(json.dumps(d) + "\n" for d in D); print(s, len(D), "documents", sum(len(d["tokens"]) for d in D), "tokens", sum(sum(d["gen"][1:]) for d in D), "scored,", e, "of them empty think blocks; longest", max(len(d["tokens"]) for d in D), dict(collections.Counter(d["source"] for d in D).most_common(6)))
