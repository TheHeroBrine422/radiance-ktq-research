#!/usr/bin/env python3
"""build510.py CTX.jsonl GENDIR OUTDIR (VM, mistral-common venv; INDEX #494): the documents and packs from the generated turns.
A document = the prompt ids + the server's generated ids, written as text (radiance's recorder takes text); score_from = prompt length - 1, so the golden's rows
are exactly the generated turn (position p predicts p + 1), all of them model-written: nemochonk's template writes nothing inside an assistant turn, so gen.u8 and
gen.u8.model are all ones.  Dropped: cut-off replies, replies that do not round-trip, text that does not tokenise back to the same ids.
Writes OUTDIR/{nemo-tools.jsonl, meta.jsonl, ids.i32} and adds packs nemo-tools-{fit1,judge1,judge2} to corpora/packs/registry.json (ids, hashes, labels; no text)."""
import collections, hashlib, json, os, random, sys
import numpy as np
from tokenizers import Tokenizer
import nemo

CTX, GEN, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__)); REG = os.path.join(HERE, "..", "..", "corpora", "packs", "registry.json")
THINK, ENDTHINK, CALLS = 34, 35, 9
tk = Tokenizer.from_file(os.path.join(nemo.TOK, "tokenizer.json")); tk.no_truncation()
docs, drop = [], collections.Counter()
for d in map(json.loads, open(CTX)):
    if nemo.server_rewrites_floats(d["messages"], d["tools"]): drop["float the server rewrites"] += 1; continue
    r = json.load(open(f"{GEN}/{d['k']}.json"))
    if not r.get("prompt_matches", True): drop["server's prompt token count differs"] += 1; continue
    if r["finish"] == "length": drop["cut off at 12k"] += 1; continue
    if nemo.roundtrips(d, r) is not True: drop["reply does not round-trip"] += 1; continue
    full, gen = r["prompt_ids"] + r["gen_ids"], r["gen_ids"]
    text = tk.decode(full, skip_special_tokens=False)
    if tk.encode(text, add_special_tokens=False).ids != full: drop["text does not tokenise back"] += 1; continue
    calls = len(r["message"].get("tool_calls") or [])
    docs.append({"k": d["k"], "src": d["id"], "kind": d["kind"], "group": d["group"], "effort": d["effort"], "after_tool": d["after_tool"], "ref_27b": d["ref"], "calls": calls,
                 "called": "none" if calls == 0 else "one" if calls == 1 else "several", "thought": gen[0] == THINK, "prompt_tokens": len(r["prompt_ids"]), "tokens": len(full),
                 "scored": len(gen), "prompt": text, "ids": full})
rng = random.Random("494-split")
strata = collections.defaultdict(list)
for d in docs: strata[(d["called"], d["src"][:5], d["prompt_tokens"] >= 8000)].append(d)
order = []
for key in sorted(strata):                       # a stratum's documents at even steps through the list, so every third of it has the same mix
    v = strata[key]; rng.shuffle(v); off = rng.random()
    order += [((i + off) / len(v), rng.random(), d) for i, d in enumerate(v)]
order = [d for _, _, d in sorted(order, key=lambda x: x[:2])]
cyc = ["nemo-tools-fit1", "nemo-tools-judge1"]; packs = collections.defaultdict(list)
for i, d in enumerate(order):
    name = cyc[i % 2] if len(packs[cyc[0]]) < 50 or len(packs[cyc[1]]) < 50 else None
    if name is None or len(packs[name]) >= 50:
        name = "nemo-tools-judge2" if all(len(packs[c]) >= 50 for c in cyc) else min(cyc, key=lambda c: len(packs[c]))
    packs[name].append(d)
os.makedirs(OUT, exist_ok=True)
for name, v in packs.items():
    for d in v: d["pack"] = name
flat = [d for name in ("nemo-tools-fit1", "nemo-tools-judge1", "nemo-tools-judge2") for d in packs[name]]
for i, d in enumerate(flat): d["i"] = i
with open(f"{OUT}/nemo-tools.jsonl", "w") as f, open(f"{OUT}/meta.jsonl", "w") as g:
    for d in flat:
        f.write(json.dumps({"id": f"nemo:{d['k']}", "prompt": d["prompt"], "score_from": d["prompt_tokens"] - 1, "source": "nemo-tools"}, ensure_ascii=False) + "\n")
        g.write(json.dumps(dict({x: d[x] for x in d if x not in ("prompt", "ids")}, pack=d["pack"])) + "\n")
np.concatenate([np.array(d["ids"], np.int32) for d in flat]).tofile(f"{OUT}/ids.i32")   # what the golden's tokens.i32 must hold
z = json.load(open(REG))
assert not any(n in z["packs"] and z["packs"][n]["uses"] for n in packs), "a pack of this name has been read: it is fixed"
for name, v in packs.items():
    z["packs"][name] = {"note": "nemochonk only: turns written by nemochonk-nano-95b-a7b (the served file is keptn's KTQ-V1 'uncensored' quant, not the original), contexts from w230's "
                        "public documents; rendered with the original tekken encoding; bf16 golden = the release weights (ref.rad)", "source": "nemo-tools", "role": name.split("-")[-1].rstrip("12"),
                        "corpus": "w510-nemo", "gold_dir": "/hero/q27/w510/golden", "uses": [],
                        "docs": [{"id": f"nemo:{d['k']}", "golden": "nemo-tools", "i": d["i"], "sha": hashlib.sha256(d["prompt"].encode()).hexdigest()[:16], "tokens": d["tokens"], "rows": d["scored"],
                                  "context": d["src"], "ref": "call" if d["calls"] else "decline", "calls": d["calls"], "after_tool": d["after_tool"], "effort": d["effort"], "group": d["group"]} for d in v]}
    z["stats"][name] = {"documents": len(v), "tokens": sum(d["tokens"] for d in v), "scored": sum(d["scored"] for d in v), "called": dict(collections.Counter(d["called"] for d in v)),
                        "after a tool result": sum(d["after_tool"] for d in v), "agent": sum(d["src"].startswith("tset1") for d in v), "low effort": sum(d["effort"] == "low" for d in v)}
with open(REG + ".part", "w") as f: json.dump(z, f, indent=0)
os.replace(REG + ".part", REG)
print("kept", len(flat), "dropped", dict(drop))
for n in sorted(packs): print(n, z["stats"][n])
print("all: called", dict(collections.Counter(d["called"] for d in flat)), "| thought", sum(d["thought"] for d in flat), "| tokens", sum(d["tokens"] for d in flat), "scored", sum(d["scored"] for d in flat),
      "| longest", max(d["tokens"] for d in flat), "| median scored", sorted(d["scored"] for d in flat)[len(flat) // 2])
print("27B's turn -> nemochonk's:", dict(collections.Counter((d["ref_27b"], d["called"]) for d in flat)))
