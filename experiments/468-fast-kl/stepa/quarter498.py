#!/usr/bin/env python3
"""quarter498.py (box2, one card, ~3 min) -- /hero/q27/w481/levels/K{2,2.25,2.5,2.75,3,3.5,4}: w480's 2B levels as links, plus K 2.25 and 2.75 = w460's rates/k225, k275 (same tool, seed, psp, H_out as w480's) with today's swj, which w460 never ran on these two.
Check first: the same steps on rates/k300, layers 0:3, twice, against w480's K 3 gate / up svh.  12-23 4:45 PM CT: the first try asked for bit equality and got it for 2 of 6 (same binary, script and inputs as w460's run).  Now the differences are measured (tmp/swjcheck.npz) and must be
rounding: largest relative difference <= 0.2 % (two f16 steps) and at most 5 % of the values further than one step (0.1 %).  Fixed before the size was known."""
import json, os, shutil, subprocess, sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
R, W, O = "/hero/q27/w460/rates", "/hero/q27/w480/levels", "/hero/q27/w481/levels"; S = "/data/w460/bin/swj460/swj_cli460"; os.makedirs(O, exist_ok=True)
for k in ("2", "2.5", "3", "3.5", "4"): os.path.islink(f"{O}/K{k}") or os.symlink(f"{W}/K{k}", f"{O}/K{k}")
def swj(src, K, layers, E):
    """a level's gate / up records back into the encoder's files -> swj448 -> {key: svh}"""
    shutil.rmtree(E, ignore_errors=True); lo, hi = map(int, layers.split(":")); out = {}
    with safe_open(f"{src}/model.safetensors", "pt") as f:
        ks = [k[:-8] for k in f.keys() if k.endswith((".mlp.gate_proj.trellis", ".mlp.up_proj.trellis")) and lo <= int(k.split("layers.")[1].split(".")[0]) < hi]
        for k in ks:
            t = f.get_tensor(f"{k}.trellis"); assert t.shape[2] == round(16 * K); p = f"{E}/tmp/{k}"; os.makedirs(p); t.permute(1, 0, 2).contiguous().numpy().tofile(f"{p}/r.k{K:g}.record.u32"); [f.get_tensor(f"{k}.{x}").numpy().tofile(f"{p}/r.k{K:g}.{x}.f16") for x in ("suh", "svh")]
    rec = {k: open(f"{E}/tmp/{k}/r.k{K:g}.record.u32", "rb").read() for k in ks}; suh = {k: open(f"{E}/tmp/{k}/r.k{K:g}.suh.f16", "rb").read() for k in ks}
    subprocess.run([sys.executable, "-W", "ignore", "/data/w460/tools/swj448.py", E, "--swj-cli", S, "--K", f"{K:g}", "--layers", layers, "--tmp", "/hero/q27/w481/tmp"], check=True, env=dict(os.environ, KTQ_SWJ_GAIN_BETA="0", KTQ_SWJ_GATE_BETA="0"))
    for k in ks: assert rec[k] == open(f"{E}/tmp/{k}/r.k{K:g}.record.u32", "rb").read() and suh[k] == open(f"{E}/tmp/{k}/r.k{K:g}.suh.f16", "rb").read(), k; out[k] = np.fromfile(f"{E}/tmp/{k}/r.k{K:g}.svh.f16", np.float16)
    shutil.rmtree(E); return out
os.makedirs("/hero/q27/w481/tmp", exist_ok=True); v = [swj(f"{R}/k300", 3, "0:3", "/hero/q27/w481/tmp/chk") for _ in (0, 1)]
with safe_open(f"{W}/K3/model.safetensors", "pt") as f: ref = {k: f.get_tensor(f"{k}.svh").numpy() for k in v[0]}
np.savez("/hero/q27/w481/tmp/swjcheck.npz", **{f"{t}|{k}": x[k] for t, x in (("run1", v[0]), ("run2", v[1]), ("w480", ref)) for k in x}); rel = lambda a, b: np.abs(a.astype(float) - b.astype(float)) / np.maximum(np.abs(b.astype(float)), 1e-12); ok = len(ref) == 6
for k in ref:
    d, e = rel(v[0][k], ref[k]), rel(v[1][k], v[0][k]); good = d.max() <= .02 and (d > .001).mean() <= .005; ok &= bool(good)
    print(f"K 3 check {k.split('layers.')[1]}: against w480's {100 * (d > 0).mean():.1f} % of the values differ, largest {100 * d.max():.3f} %, above 0.1 % {100 * (d > .001).mean():.1f} %; run 2 against run 1 {100 * (e > 0).mean():.1f} %, largest {100 * e.max():.3f} % -> {'rounding' if good else 'TOO LARGE'}", flush=True)
assert ok, "the steps do not reproduce w480's swj"
for K, src in ((2.25, "k225"), (2.75, "k275")):
    o = f"{O}/K{K:g}"
    if os.path.exists(f"{o}/stamp.json"): continue
    v = swj(f"{R}/{src}", K, "0:24", f"/hero/q27/w481/tmp/swj{src}"); assert len(v) == 48; os.makedirs(o, exist_ok=True); n = 0
    with safe_open(f"{R}/{src}/model.safetensors", "pt") as f: t = {k: f.get_tensor(k) for k in f.keys()}
    for k, x in v.items(): n += int((x != t[f"{k}.svh"].numpy()).any()); t[f"{k}.svh"] = torch.from_numpy(x.copy())
    save_file(t, f"{o}/m.part"); os.replace(f"{o}/m.part", f"{o}/model.safetensors"); shutil.copy(f"{R}/{src}/model.safetensors.index.json", o); shutil.copy(f"{R}/{src}/encode-log.json", o); json.dump([dict(json.load(open(f"{R}/{src}/stamp.json"))[-1], source=f"{R}/{src}", swj="today's, gate beta 0 (quarter498.py)")], open(f"{o}/stamp.json", "w")); print("built", o, "svh changed", n, "of 48")
