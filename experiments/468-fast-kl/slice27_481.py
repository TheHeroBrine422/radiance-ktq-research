#!/usr/bin/env python3
"""slice27_481.py OUT GDIR (box2, CPU): the 27B's gradient documents = a seeded subset of G (~GTOK tokens, same category shares) + all of GT; the token ids are checked against the 27B's own calib golden.  Writes OUT/{G,GT}.jsonl, OUT/specs.json (w438's levels)."""
import collections, glob, json, os, sys
import numpy as np
out, gd = sys.argv[1:3]; GTOK = 60000; os.makedirs(out, exist_ok=True)
C = "/data/q27/challenge/golden/calib"; m = json.load(open(f"{C}/kld.json"))["docs"]; off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])]); tok = np.memmap(f"{C}/tokens.i32", np.int32, "r")
D = {p: [json.loads(l) for l in open(f"{gd}/{p}.jsonl")] for p in ("G", "GT")}; bad = 0
for d in D["G"] + D["GT"]: t = tok[off[d["doc"]]:off[d["doc"] + 1]][:len(d["tokens"])]; bad += not np.array_equal(t, d["tokens"])
print("documents whose tokens differ from the 27B golden's:", bad); assert bad == 0
tot = sum(len(d["tokens"]) for d in D["G"]); by = collections.defaultdict(list); [by[d["category"]].append(d) for d in D["G"]]; rng = np.random.default_rng(481); S = []
for c, ds in sorted(by.items()):
    want, got = GTOK / tot * sum(len(d["tokens"]) for d in ds), 0
    for i in rng.permutation(len(ds)):
        if got >= want: break
        S.append(ds[i]); got += len(ds[i]["tokens"])
for p, ds in (("G", S), ("GT", D["GT"])): open(f"{out}/{p}.jsonl", "w").writelines(json.dumps(d) + "\n" for d in ds); print(p, len(ds), sum(len(d["tokens"]) for d in ds), sum(sum(d["gen"][1:]) for d in ds))
json.dump([{"name": os.path.basename(d[:-6]), "stack": [d]} for d in sorted(glob.glob("/hero/q27/w438/lv/*/trunk"))], open(f"{out}/specs.json", "w"), indent=0)
