"""w409: the swj-rows calibration corpus = documents of the calib FIT pool (corpora/pools/pools-v3.json), chosen by a fixed seed until
~TOKENS tokens, as radiance's --calib-corpus JSONL ({"prompt", "source", "doc"}) in seeded-shuffle order, plus the document list.
python3 mkcorpus409.py POOLS.json CALIB.jsonl OUT_DIR [TOKENS=1000000] [SEED=409]
Writes OUT_DIR/corpus.jsonl and OUT_DIR/docs.json ([{doc, source, kind, tokens}] in corpus order, with seed / total)."""
import json, os, random, sys
pools, calib, out = sys.argv[1:4]
want = int(sys.argv[4]) if len(sys.argv) > 4 else 1_000_000
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 409
pool = json.load(open(pools))["pool"]
rows = [json.loads(l) for l in open(calib)]
assert len(rows) == len(pool), (len(rows), len(pool))
fit = [i for i, p in enumerate(pool) if p == "fit"]
random.Random(seed).shuffle(fit)
picked, tot = [], 0
for i in fit:
    if tot >= want: break
    picked.append(i); tot += rows[i]["tokens"]
os.makedirs(out, exist_ok=True)
with open(out + "/corpus.jsonl", "w") as f:
    for i in picked:
        f.write(json.dumps({"prompt": rows[i]["prompt"], "source": rows[i]["source"], "doc": i}) + "\n")
json.dump({"seed": seed, "pool": "fit", "want_tokens": want, "n_docs": len(picked), "tokens": tot, "fit_docs": len(fit),
           "docs": [{"doc": i, "source": rows[i]["source"], "kind": rows[i]["kind"], "tokens": rows[i]["tokens"]} for i in picked]},
          open(out + "/docs.json", "w"), indent=1)
print(f"fit pool {len(fit)} docs; picked {len(picked)} docs / {tot} tokens (seed {seed}), max doc {max(rows[i]['tokens'] for i in picked)}")
