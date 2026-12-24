#!/usr/bin/env python3
"""mkspecs481.py OUTDIR (box2): the 2B levels with known KL that still exist here -> frozen.json (root's codes, other scales) and reenc.json (other codes)."""
import glob, json, os, sys
ROOT, W = "/data/w436/enc/root", "/hero/q27/w481"; F, R = [], []
F.append({"name": "root-none", "stack": [ROOT]}); F.append({"name": "root-swj", "stack": ["/data/w448/lv/root-swj"]})
for d in sorted(glob.glob("/data/w460/res/fz-*/svh")): F.append({"name": d.split("/")[-2], "stack": [ROOT], "scales": d})
for d in sorted(glob.glob(f"{W}/scales/*-fz/svh")): F.append({"name": d.split("/")[-2], "stack": [ROOT], "scales": d})
for f in sorted(glob.glob(f"{W}/scales/w464/*.safetensors")): F.append({"name": "x464-" + os.path.basename(f)[:-12], "stack": [ROOT], "scales": f})
for d in sorted(glob.glob("/data/w446/enc/*")): R.append({"name": os.path.basename(d), "stack": [ROOT, d]})
for d in sorted(glob.glob("/data/w453/enc/*")): R.append({"name": os.path.basename(d), "stack": [d]})
for d in sorted(glob.glob("/data/w460/enc/*")) + sorted(glob.glob("/data/w482/enc/*")) + sorted(glob.glob("/hero/q27/w482/2b/enc/*")):
    if os.path.exists(f"{d}/model.safetensors"): R.append({"name": os.path.basename(d), "stack": [d]})
R.append({"name": "smoke-noop", "stack": ["/data/w448/lv/smoke-noop"]}); R.append({"name": "root", "stack": [ROOT]})
for n, s in (("frozen", F), ("reenc", R)): json.dump(s, open(f"{sys.argv[1]}/{n}.json", "w"), indent=0); print(n, len(s), [x["name"] for x in s])
S = {s["name"]: s for s in F + R}; P = []
for x in ("p0120-s1", "e0035-s1", "dial-gu-300", "p0120-s2", "p0120-s3"):
    if x not in S: continue
    P.append({"name": f"{x}.whole", "base": S["root"], "with": S[x], "layers": [0, 24], "fam": "all"})
    for lo, hi in ((0, 8), (8, 16), (16, 24)): P.append({"name": f"{x}.L{lo}-{hi}", "base": S["root"], "with": S[x], "layers": [lo, hi], "fam": "all"})
    if not x.startswith("p0120-s") or x == "p0120-s1":
        for f in ("mix", "mlp"): P.append({"name": f"{x}.{f}", "base": S["root"], "with": S[x], "layers": [0, 24], "fam": f})
P.insert(0, {"name": "root", "base": S["root"], "with": S["root"], "layers": [0, 0], "fam": "all"})
json.dump(P, open(f"{sys.argv[1]}/partial.json", "w"), indent=0); print("partial", len(P))
