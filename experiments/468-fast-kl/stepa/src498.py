#!/usr/bin/env python3
"""src498.py a MIX OUT.json | b MIX LEVELDIR OUT.json (box2; b on a card) -- {tensor key: level directory} of mix MIX (n/mixes.json).
a = the seed-0 levels in /hero/q27/w481/levels.  b = a second draw of the whole map, every tensor with seed 1 (w480's seed480.py: encode436's call, then swj per layer): w480's seed-1 encodes where they exist, the rest encoded into /hero/q27/w481/enc.  Finished tensors are skipped; exit 75 = time is up."""
import argparse, json, os, subprocess, sys, time
import numpy as np
mode, mix = sys.argv[1:3]; un = json.load(open("n/price.json"))["units"]; m = json.load(open("n/mixes.json"))["maps"][mix]; save = lambda p, o: (json.dump(o, open(p + ".part", "w")), os.replace(p + ".part", p))
if mode == "a": save(sys.argv[3], {k: ("/hero/q27/w480/levels/K2.5" if m[u["name"]] == 2.5 else f"/hero/q27/w481/levels/K{m[u['name']]:g}") for u in un for k in u["keys"]}); sys.exit(0)
import torch
from safetensors.torch import save_file
sys.path.insert(0, "/data/w448/tools"); import encode436 as E  # noqa: E402
out, sj = sys.argv[3:5]; t0 = time.time(); B = float(os.environ.get("BUDGET", 1200)); W0, W1 = "/hero/q27/w480/enc", "/hero/q27/w481/enc"; T, S = "/data/w448/work/build/c6af85cb57e0/exl3v3_tool", "/data/w460/bin/swj460/swj_cli460"; lp, keys = E.keys_of(); info = {k[2]: k for k in keys}; new = 0; where = {}
def has(root, K, ks): d = f"{root}/s1-K{K:g}"; g = [info[k][0] for k in ks if "mlp.gate" in k]; return all(os.path.exists(f"{d}/tmp/{k}/done") for k in ks) and all(os.path.exists(f"{d}/swj.L{L}") for L in g)
for u in un:
    K, ks = m[u["name"]], u["keys"]; root = next((x for x in (W0, W1) if has(x, K, ks)), None)
    if root is None:
        if time.time() - t0 > B or os.path.exists(os.environ.get("LABQ_YIELD", "/nonexistent")): print("time is up,", new, "tensors encoded"); sys.exit(75)
        root = W1; d = f"{W1}/s1-K{K:g}"; ns = argparse.Namespace(out=d, tool=T, K=K, seed=1, no_hout=False, hout=E.HOUT, no_psp=False, jobs=1); new += len(ks); os.makedirs("/hero/q27/w481/tmp", exist_ok=True)
        for k in ks: E.encode(ns, lp, [info[k]])
        for L in sorted({info[k][0] for k in ks if "mlp.gate" in k}): subprocess.run([sys.executable, "-W", "ignore", "/data/w460/tools/swj448.py", d, "--swj-cli", S, "--K", f"{K:g}", "--layers", f"{L}:{L + 1}", "--tmp", "/hero/q27/w481/tmp"], check=True, env=dict(os.environ, KTQ_SWJ_GAIN_BETA="0", KTQ_SWJ_GATE_BETA="0")); open(f"{d}/swj.L{L}", "w").close()
        assert has(W1, K, ks), (u["name"], K)
    where.update({k: (root, K) for k in ks})
ts = {}
for k, (root, K) in where.items():
    pre = f"{root}/s1-K{K:g}/tmp/{k}/r.k{K:g}"; suh, svh = (np.fromfile(f"{pre}.{x}.f16", np.float16) for x in ("suh", "svh")); q = np.fromfile(pre + ".record.u32", np.uint32)
    ts[f"{k}.trellis"] = torch.from_numpy(q.view(np.int16).reshape(len(svh) // 16, len(suh) // 16, round(16 * K)).transpose(1, 0, 2).copy()); ts[f"{k}.suh"], ts[f"{k}.svh"], ts[f"{k}.mul1"] = torch.from_numpy(suh.copy()), torch.from_numpy(svh.copy()), torch.zeros(1, dtype=torch.int8)
assert len(ts) == 600; os.makedirs(out, exist_ok=True); save_file(ts, f"{out}/m.part"); os.replace(f"{out}/m.part", f"{out}/model.safetensors"); json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in ts}}, open(f"{out}/model.safetensors.index.json", "w")); json.dump([{"codebook": "mad", "args": {"codebook": "mad"}, "map": f"w498-{mix}", "seed": 1}], open(f"{out}/stamp.json", "w"))
save(sj, {k: os.path.abspath(out) for k in where}); print(f"second draw of {mix}: {new} tensors encoded now, {time.time() - t0:.0f}s")
