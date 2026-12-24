#!/usr/bin/env python3
"""select498.py OUT USED.json LEDGER-IDS.json (colo, CPU; #468, 2B loop from D1) -- JT, a fresh judge slice of general text: 400 new documents, public xcorp-v1 only, w480's category mix (select27lad.py) and w338's dedup, at most 4,096 tokens, seed 498.
Out: every id any ledger line or w480 list names, and near-copies (>= 10 % of the 8-token windows) of all of those, of calib and of every golden.  Untrained levels only."""
import json, os, sys
sys.path.insert(0, "/data/xgap/w338/code"); OUT, used, led = sys.argv[1:4]; sys.argv = ["select338", OUT, "--seed", "498", "--cap", "4096"]
import select338 as S
X = set(json.load(open(used))) | set(json.load(open(led))) | set(S.F314)
for p in ("cx", "xc"): X |= {json.loads(l)["oid"] for l in open(f"/data/xgap/w338/sets/{p}.manifest.jsonl")}
for f in ("xg-judge.meta.jsonl", "xg-scr1.meta.jsonl"): X |= {json.loads(l).get("id") or json.loads(l).get("oid") for l in open(f"/data/xgap/v1/screen1/{f}")}
ALL = S.manifest(); n = 0
for m in ALL:
    if m["id"] in X and m["origin"] != "calib" and m["tokens"] <= 40000 and "pisess" not in m["file"]: S.accept_windows(S.ids_of(S.text_of(m))); n += 1
print("used ids", len(X), "windows of", n, "used documents loaded", flush=True)
M = [m for m in ALL if m["origin"] == "xcorp-v1" and not m["holdout"] and "pisess" not in m["file"] and "pisess" not in str(m.get("xcorp_file")) and m["id"] not in X]; docs = []
MIX = {"code": 104, "web": 80, "multilingual": 52, "qa": 36, "math": 40, "encyclopedic": 20, "chat": 28, "books": 13, "reasoning": 11, "science": 12, "legal": 4}; assert sum(MIX.values()) == 400
for c, k in MIX.items():
    pool = [m for m in M if m["category"] == c]; rr = S.RR(pool, lambda m: m["source"], 498 + sum(map(ord, c))); got = tried = 0
    while got < k and not rr.empty():
        m = rr.next(); tried += 1
        if not 60 <= m["tokens"] <= 4096: continue
        d = S.try_accept(S.rec_of(m), "jt", True, True, part="text:" + c)
        if d is None or d["cut"]: continue
        docs.append(d); got += 1
    print(f"{c}: {got} of {k} (tried {tried}, pool {len(pool)})", flush=True)
assert not {d["oid"] for d in docs} & X; os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/jt.jsonl", "w") as f:
    for d in docs: f.write(json.dumps({k: d[k] for k in ("oid", "source", "category", "part", "kind", "tokens", "gen_rows", "sha256", "prompt")}) + "\n")
print("SELECT DONE", len(docs), sum(d["tokens"] for d in docs), dict(S.REJ))
