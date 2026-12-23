#!/usr/bin/env python3
"""check491.py REF.npz TOKENIZER.json OUT.npz: per scored position the token class, and the checks of the scored mask and of the bf16 teacher's view."""
import collections, json, sys
import numpy as np
from tokenizers import Tokenizer
from classify491 import CLASSES, assistant_turns, classify_turn

z = np.load(sys.argv[1]); tk = Tokenizer.from_file(sys.argv[2]); meta = json.loads(str(z["meta"]))
S, E = tk.token_to_id("<|im_start|>"), tk.token_to_id("<|im_end|>"); HEAD = tk.encode("assistant\n", add_special_tokens=False).ids
one = {}
def piece(t):
    if t not in one: one[t] = tk.decode([t], skip_special_tokens=False)
    return one[t]

def pieces(ids):
    out, prev, start = [], "", 0
    for k in range(len(ids)):                                          # incremental, so multi-byte characters stay whole
        s = tk.decode(ids[start:k + 1], skip_special_tokens=False)
        if s.endswith("�"): out.append(""); continue
        out.append(s[len(prev):]); prev = s
        if k - start > 8: start, prev = k, tk.decode(ids[k:k + 1], skip_special_tokens=False)
    return out

out, info = {}, []
for m in meta:
    i = m["i"]; ids = z[f"tok_{i}"].tolist(); j = z[f"j_{i}"]; turns = assistant_turns(ids, S, E, HEAD)
    cls = np.full(len(ids), -1, np.int8); calls = 0
    for a, b in turns:
        c = classify_turn(pieces(ids[a:b])); cls[a:b] = [CLASSES.index(x) for x in c]; calls += "name" in c
    out[f"cls_{i}"] = cls[j + 1]
    scored = np.zeros(len(ids), bool); scored[j + 1] = True
    chat = bool(turns)
    info.append(dict(m, chat=chat, turns=len(turns), call_turns=calls, scored=len(j), scored_outside=int((scored & (cls < 0)).sum()) if chat else 0,
                     unscored_inside=int((~scored & (cls >= 0))[1:].sum()), tools="<tools>" in tk.decode(ids[:2000], skip_special_tokens=False)))
np.savez_compressed(sys.argv[3], info=json.dumps(info), **out)

src = lambda s: s if s in ("glaive-fc-v2", "hermes-fc", "when2call") else "agentic" if s.startswith("swe") else "chat/other" 
g = collections.defaultdict(list)
for m in info: g[src(m["source"]) if m["chat"] else "plain docs"].append(m)
print("source | docs | with tools | with a call | scored | scored outside assistant turns | assistant tokens not scored")
for k, v in g.items():
    print(k, len(v), sum(m["tools"] for m in v), sum(m["call_turns"] > 0 for m in v), sum(m["scored"] for m in v), sum(m["scored_outside"] for m in v), sum(m["unscored_inside"] for m in v))
# teacher view per class
st = collections.defaultdict(lambda: [0, 0, 0.0, 0])
for m in info:
    if not m["chat"]: continue
    i = m["i"]; ids = z[f"tok_{i}"]; j = z[f"j_{i}"]; c = out[f"cls_{i}"]; lp = z[f"tlp_{i}"]; top = z[f"ttop_{i}"]
    for k in range(len(j)):
        if c[k] < 0: continue
        for key in ((src(m["source"]), CLASSES[c[k]]), ("all", CLASSES[c[k]])):
            v = st[key]; v[0] += 1; v[1] += top[k] == ids[j[k] + 1]; v[2] += lp[k] if np.isfinite(lp[k]) else -12.0; v[3] += z[f"tp_{i}"][k] >= 0.99
print("\nsource class | tokens | bf16 top-1 = reference | mean bf16 log-prob of reference | bf16 top-1 prob >= 0.99")
for key in sorted(st, key=lambda k: (k[0], CLASSES.index(k[1]))):
    n, a, l, s = st[key]; print(f"{key[0]:13s} {key[1]:8s} {n:7d} {a / n:.2f} {l / n:6.2f} {s / n:.2f}")
