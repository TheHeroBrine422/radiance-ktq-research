#!/usr/bin/env python3
"""used_ids338.py OUT.json (box2) -- w338: every xgap-v1 manifest id (xg-*) and xcorp meta doc index found in any corpus.meta.jsonl / *.meta.jsonl under /data/q27
(goldens, training corpora, judges): the "used" sets the fresh pools must avoid. Ids only; nothing per-document leaves the machine except into colo (ours)."""
import json, os, sys, collections
used_xg = collections.defaultdict(set); used_xc = collections.defaultdict(set)
files = []
for root, ds, fs in os.walk("/data/q27"):
    ds[:] = [d for d in ds if d not in ("venv", "models", "runs", "scores", "L", "levels309", "levels", "arms")]
    for f in fs:
        if f.endswith("meta.jsonl") or f == "corpus.meta.jsonl": files.append(os.path.join(root, f))
for p in sorted(files):
    n = 0
    try:
        for l in open(p):
            try: r = json.loads(l)
            except Exception: continue
            n += 1
            for k in ("xg_id", "sidx", "src_doc", "id"):
                v = r.get(k)
                if isinstance(v, str) and v.startswith("xg-"): used_xg[v].add(os.path.relpath(p, "/data/q27"))
            if "doc" in r and isinstance(r["doc"], int) and "source" in r and "category" in r and "xg_id" not in r:
                used_xc[f"{r['source']}|{r['doc']}"].add(os.path.relpath(p, "/data/q27"))
    except Exception as e: print("skip", p, e)
    print(p, n, flush=True)
json.dump({"xg": {k: sorted(v) for k, v in used_xg.items()}, "xc": {k: sorted(v) for k, v in used_xc.items()}}, open(sys.argv[1], "w"))
print(len(used_xg), "xg ids,", len(used_xc), "xc doc keys")
