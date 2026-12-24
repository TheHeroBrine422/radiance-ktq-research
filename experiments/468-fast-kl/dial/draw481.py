#!/usr/bin/env python3
"""draw481.py ROUND (box2, one card): a second encode of the loop's mix L<ROUND>, all 150 tensors with seed 1 (w480's seed480.py: encode436's call, then swj per layer).  Tensors w480 already has with seed 1 at that K are used as they are; the rest goes to /hero/q27/w481/enc.
-> eq/draw-<ROUND>/ (level), eq/src-b<ROUND>.json, eq/src-b0.json (uniform's seed-1 level).  Finished tensors are skipped; exit 75 = time is up."""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch
from safetensors.torch import save_file
sys.path.insert(0, "/data/w448/tools"); import encode436 as E  # noqa: E402
r = sys.argv[1]; t0 = time.time(); B = float(os.environ.get("BUDGET", 1200)); W0, W1 = "/hero/q27/w480/enc", "/hero/q27/w481/enc"; T, S = "/data/w448/work/build/c6af85cb57e0/exl3v3_tool", "/data/w460/bin/swj460/swj_cli460"
un = json.load(open("eq/price.json"))["units"]; m = json.load(open("eq/mixes.json"))["maps"][f"L{r}"]; lp, keys = E.keys_of(); info = {k[2]: k for k in keys}; out = f"eq/draw-{r}"; new = 0; where = {}
def has(root, K, ks): d = f"{root}/s1-K{K:g}"; g = [info[k][0] for k in ks if "mlp.gate" in k]; return all(os.path.exists(f"{d}/tmp/{k}/done") for k in ks) and all(os.path.exists(f"{d}/swj.L{L}") for L in g)
for u in un:
    K, ks = m[u["name"]], u["keys"]; root = next((x for x in (W0, W1) if has(x, K, ks)), None)
    if root is None:
        if time.time() - t0 > B: print("time is up,", new, "tensors encoded"); sys.exit(75)
        root = W1; d = f"{W1}/s1-K{K:g}"; ns = argparse.Namespace(out=d, tool=T, K=K, seed=1, no_hout=False, hout=E.HOUT, no_psp=False, jobs=1); new += len(ks)
        for k in ks: E.encode(ns, lp, [info[k]])
        for L in sorted({info[k][0] for k in ks if "mlp.gate" in k}): os.makedirs("/hero/q27/w481/tmp", exist_ok=True); subprocess.run([sys.executable, "-W", "ignore", "/data/w460/tools/swj448.py", d, "--swj-cli", S, "--K", f"{K:g}", "--layers", f"{L}:{L + 1}", "--tmp", "/hero/q27/w481/tmp"], check=True, env=dict(os.environ, KTQ_SWJ_GAIN_BETA="0", KTQ_SWJ_GATE_BETA="0")); open(f"{d}/swj.L{L}", "w").close()
        assert has(W1, K, ks), (u["name"], K)
    where.update({k: (root, K) for k in ks})
ts = {}
for k, (root, K) in where.items():
    pre = f"{root}/s1-K{K:g}/tmp/{k}/r.k{K:g}"; suh, svh = (np.fromfile(f"{pre}.{x}.f16", np.float16) for x in ("suh", "svh")); q = np.fromfile(pre + ".record.u32", np.uint32)
    ts[f"{k}.trellis"] = torch.from_numpy(q.view(np.int16).reshape(len(svh) // 16, len(suh) // 16, round(16 * K)).transpose(1, 0, 2).copy()); ts[f"{k}.suh"], ts[f"{k}.svh"], ts[f"{k}.mul1"] = torch.from_numpy(suh.copy()), torch.from_numpy(svh.copy()), torch.zeros(1, dtype=torch.int8)
assert len(ts) == 600; os.makedirs(out, exist_ok=True); save_file(ts, f"{out}/m.part"); os.replace(f"{out}/m.part", f"{out}/model.safetensors"); json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in ts}}, open(f"{out}/model.safetensors.index.json", "w")); json.dump([{"codebook": "mad", "args": {"codebook": "mad"}, "map": f"w481-L{r}", "seed": 1}], open(f"{out}/stamp.json", "w"))
for n, d in ((r, os.path.abspath(out)), ("0", "/hero/q27/w480/levels/U-2.5-s1")): json.dump({k: d for k in where}, open(f"eq/src-b{n}.json", "w"))
print(f"second encode of L{r}: {new} tensors encoded now, {len(where)} in all, {time.time() - t0:.0f}s")
