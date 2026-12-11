#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkdocs344.py GENDIR OUTDIR [--chunk-tokens 400000] (box2 CPU) -- w344: turn the generated multi-turn chats (GENDIR/f/*.json = Qwen4-written, GENDIR/s/*.json = 27B-written; gen_f344.py / run_s344.py)
into golden-recording documents in chain232's layout (as select338 / select335): OUTDIR/docs/xg-fin.c<k>.jsonl (+ .meta.jsonl), xg-fin.jsonl (+ meta), xg-fin.chunks.json, xg-fin.stats.json; 400k-token chunks, deepest first.
Document = the whole chat rendered with the Qwen3.8 template, thinking off (xgap render_chat: every assistant turn carries the empty think block); the gen mask (genmask181) marks the assistant turns. A chat needs >= 3 complete
assistant turns (the generators already cut an unfinished turn and everything after it). Ids f344-mt{F|S}-<chat index>. Writes the per-arm table to OUTDIR/stats344.json. No half split: this is a TRAINING stratum."""
import argparse, collections, hashlib, json, os, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("gen"); ap.add_argument("out"); ap.add_argument("--chunk-tokens", type=int, default=400_000)
a = ap.parse_args()
sys.path.insert(0, "/data/q27/w338/code/tools/qad/qad181")
import genmask181 as G
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/q27/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
docs = []; st = collections.Counter()
for arm in ("f", "s"):
    d = f"{a.gen}/{arm}"
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"): continue
        r = json.load(open(f"{d}/{fn}")); n = len(r["asst"])
        if n < 3: st[f"{arm}-short"] += 1; continue
        msgs = []
        for u, s in zip(r["users"][:n], r["asst"]):
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": s}]
        prompt = TK.apply_chat_template(msgs, tokenize=False, enable_thinking=False)       # = xgap common.render_chat for a chat without reasoning (thinking off: every assistant turn carries the empty think block)
        ids = np.asarray(TK(prompt, add_special_tokens=False)["input_ids"], np.int64)
        gr = int(G.doc_gen(ids, S_, E_, A_, NL_)[1:].sum())
        docs.append({"source": "wildchat-regen-" + ("qwen4" if arm == "f" else "27b"), "category": "chat", "kind": "chat", "xg_id": "f344-mt" + arm.upper() + r["id"][len("w344-mt-"):], "cell": f"mt-{arm.upper()}-{r['stratum']}",
                     "tokens": int(len(ids)), "gen_rows": gr, "asst_turns": n, "users_total": r["users_total"], "lang": r["lang"], "arm": arm.upper(), "chat": r["id"], "hash": r["hash"],
                     "writer": r["model"], "sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt": prompt})
        st[f"{arm}-docs"] += 1; st[f"{arm}-tokens"] += int(len(ids)); st[f"{arm}-gen_rows"] += gr; st[f"{arm}-turns"] += n
docs.sort(key=lambda d: (-d["tokens"], d["xg_id"])); chunks = [[]]; acc = 0
for d in docs:
    if chunks[-1] and acc >= a.chunk_tokens: chunks.append([]); acc = 0
    chunks[-1].append(d); acc += d["tokens"]
od = f"{a.out}/docs"; os.makedirs(od, exist_ok=True); info = []
ROW = ("source", "category", "kind", "xg_id", "cell", "tokens", "gen_rows")        # chain232's row fields (+ prompt in the document file)


def wr(path, items, prompts):
    with open(path + ".part", "w") as f:
        for d in items:
            row = {k: d[k] for k in ROW}
            if prompts: row["prompt"] = d["prompt"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)


for k, ch in enumerate(chunks):
    ch = sorted(ch, key=lambda d: d["xg_id"]); fn = f"xg-fin.c{k}.jsonl"
    wr(f"{od}/{fn}", ch, True); wr(f"{od}/{fn}.meta.jsonl", ch, False)
    info.append({"k": k, "file": fn, "docs": len(ch), "tokens": sum(d["tokens"] for d in ch), "max_tokens": max(d["tokens"] for d in ch), "rows": sum(d["tokens"] - 1 for d in ch), "gen_rows": sum(d["gen_rows"] for d in ch)})
allc = [d for ch in chunks for d in sorted(ch, key=lambda d: d["xg_id"])]
wr(f"{od}/xg-fin.jsonl", allc, True); wr(f"{od}/xg-fin.jsonl.meta.jsonl", allc, False)
json.dump(info, open(f"{od}/xg-fin.chunks.json", "w"), indent=1)
turns = sorted(d["asst_turns"] for d in docs); toks = sorted(d["tokens"] for d in docs)
stats = {"docs": len(docs), "tokens": sum(toks), "gen_rows": sum(d["gen_rows"] for d in docs), "max_tokens": toks[-1], "asst_turns_min_med_max": [turns[0], turns[len(turns) // 2], turns[-1]],
         "tokens_p50_p90": [toks[len(toks) // 2], toks[int(len(toks) * .9)]], "by_arm": dict(st), "chunks": info}
json.dump(stats, open(f"{a.out}/stats344.json", "w"), indent=1)
with open(f"{a.out}/manifest344.jsonl", "w") as f:
    for d in allc: f.write(json.dumps({k: d[k] for k in d if k != "prompt"}, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in stats.items() if k != "chunks"}, indent=1))
