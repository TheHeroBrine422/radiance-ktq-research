#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""requant306.py (w306) -- re-encode ONE trunk tensor of a level into its trellis code with the production quantizer, and swap it into a copy of the level.

  requant306.py --key KEY --level-in DIR --level-out DIR --work DIR [--params PARAMS.pt] [--K K] [--card N]

Target: with --params, the freed master weight KEY:m of a qad306 checkpoint (fp32 -> bf16, the form of a checkpoint file); without, the ORIGINAL
checkpoint weight (the ZERO arm: re-encode without free training). The quantizer is `python -m rxq quant` (tools/pipeline, config/v3.toml: mad codebook,
qtf2 fractional K, scaled Hessian, sigma 0.025 / 0.005, H_out blocks (hout/bn1920, sigma 0.01), refit hout, scale clamp, measured drift) at the tensor's own K
(read from the level's map214.json rate of its container weight, or --K), input Hessian = the level's H_in (calib Hessians of the bf16 model, as the release;
NOT the student's). Not applied (level passes of the release): swj and the writers' C9 (alpha 0 for ffn_down: a no-op) -- the QAD scales that follow absorb swj.
Output: WORK/t-KEY.safetensors (rxq job file), WORK/result.json (requant_rel_err = |decode - target|^2 / |target|^2 and the same vs the original weight,
the released record's own decode error vs the original for reference), LEVEL_OUT = LEVEL_IN with the tensor's layer file rewritten (all other files symlinked)."""
import argparse, json, os, re, subprocess, sys, time
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True); ap.add_argument("--level-in", required=True); ap.add_argument("--level-out", required=True)
ap.add_argument("--work", required=True); ap.add_argument("--params", default=None); ap.add_argument("--K", type=float, default=None)
ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16"); ap.add_argument("--hess", default="/data/q27/challenge/hessians/calib")
ap.add_argument("--hout", default="/data/q27/w210/hout/bn1920"); ap.add_argument("--map", default="/data/q27/w214/lv/2.50/map214.json")
ap.add_argument("--card", default="0")
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
if os.path.exists(f"{a.work}/DONE"): print("done already"); sys.exit(0)
key = a.key
m = re.match(r".*\.layers\.(\d+)\.mlp\.down_proj$", key)
assert m, "only ffn_down tensors are mapped here"
layer = int(m.group(1))
K = a.K or json.load(open(a.map))["weights"][f"blk.{layer}.ffn_down.weight"]["rate"]
idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
with safe_open(f"{a.model}/{idx[key + '.weight']}", "pt") as f: w_orig = f.get_tensor(key + ".weight")
ck = a.model
if a.params:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad220")); import qad220  # noqa: F401  (params.pt pickles qad220.BK)
    z = torch.load(a.params, weights_only=False, map_location="cpu")["state"]
    W = z[key + ":m"].to(torch.bfloat16)
    assert W.shape == w_orig.shape, (W.shape, w_orig.shape)
    ck = f"{a.work}/ckpt"; os.makedirs(ck, exist_ok=True)
    save_file({key + ".weight": W.contiguous()}, f"{ck}/t.safetensors")
    json.dump({"weight_map": {key + ".weight": "t.safetensors"}}, open(f"{ck}/model.safetensors.index.json", "w"))
    tgt = W
else: tgt = w_orig
tfile = f"{a.work}/q/t-{key}.safetensors"
t0 = time.time()
if not os.path.exists(tfile):
    Q = "/data/q27"; CODE = os.path.normpath(os.path.join(HERE, "..", ".."))
    rocm = f"{Q}/venv/lib/python3.14/site-packages/_rocm_sdk_devel"
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=a.card, ROCM_HOME=rocm, ROCM_PATH=rocm, PYTORCH_ROCM_ARCH="gfx1201",
               TORCH_EXTENSIONS_DIR=f"{Q}/w306/build", EXL3_QT_OPTIMIZED="1", OMP_NUM_THREADS="4", MAX_JOBS="8", RXQ_RXM=CODE,
               RXQ_EXL3_SRC=f"{Q}/w250/stage/exl3/exllamav3/exllamav3_ext", RXQ_REFIT_CPU_FALLBACK="1",
               PYTHONPATH=f"{CODE}/tools/pipeline:{Q}/w250/stage/exl3:{Q}/w250/pylib", PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    cmd = [sys.executable, "-m", "rxq", "quant", "--keys", key, "-K", repr(K) if K != int(K) else str(int(K)), "--ckpt", ck, "--hess", a.hess,
           "--hout", a.hout, "-o", f"{a.work}/q", "--device", "0", "--save-wq"]
    env.pop("HIP_VISIBLE_DEVICES", None); env.pop("CUDA_VISIBLE_DEVICES", None)      # ROCR_VISIBLE_DEVICES alone picks the card (both set = indexed twice: card 1 failed)
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env); assert r.returncode == 0, "rxq quant failed"
assert os.path.exists(tfile), tfile
tq = time.time() - t0
new = load_file(tfile); print("t- file tensors:", {k.replace(key + ".", ""): (tuple(v.shape), str(v.dtype)) for k, v in new.items()}, flush=True)


def swap_level(lin, lout, tensors):
    """lout = lin with the layer file of `key` rewritten (tensors replaced by name); everything else symlinked to lin's real files"""
    os.makedirs(lout, exist_ok=True)
    lf = f"q-L{layer:02d}.safetensors"
    for f in os.listdir(lin):
        d = os.path.join(lout, f)
        if os.path.lexists(d): os.remove(d)
        if f != lf: os.symlink(os.path.realpath(os.path.join(lin, f)), d)
    with safe_open(os.path.join(lin, lf), "pt") as fh: old = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
    for k, v in tensors.items():
        assert k in old, (k, "not in the layer file")
        if k.endswith(".mul1"): assert old[k].dtype == v.dtype and old[k].numel() == v.numel() == 1; continue     # the codebook marker: [1] in the level, a scalar in a job file
        same = old[k].dtype == v.dtype and old[k].shape == v.shape
        kchg = os.environ.get("RQ_ALLOW_K_CHANGE") == "1" and k.endswith(".trellis") and old[k].dtype == v.dtype and old[k].shape[:-1] == v.shape[:-1]
        assert same or kchg, (k, old[k].dtype, v.dtype, old[k].shape, v.shape)     # K change (lead 12-07, rqk306): only the trellis's last dim (16·K) may differ
        old[k] = v
    save_file(old, os.path.join(lout, lf + ".part"), metadata=md or {}); os.replace(os.path.join(lout, lf + ".part"), os.path.join(lout, lf))


swap_level(a.level_in, a.level_out, new)

# decode check: the new record vs the target and vs the original weight (rxq.deq); the released record's decode error vs the original for reference
for p in (os.path.join(HERE, "..", "..", "tools", "pipeline"), os.path.join(HERE, "..", "tools", "pipeline")):
    if os.path.isdir(os.path.join(p, "rxq")): sys.path.insert(0, p); break
from rxq import deq
dev = "cuda"
res = {"key": key, "K": K, "layer": layer, "from_params": bool(a.params), "quant_s": round(tq, 1)}
try:
    wt = tgt.float().to(dev); wo = w_orig.float().to(dev)
    wn = deq.Level(a.level_out, dev).get(key); wr = deq.Level(a.level_in, dev).get(key)
    res["requant_rel_err"] = float(((wn - wt) ** 2).sum() / (wt ** 2).sum())
    res["new_vs_orig"] = float(((wn - wo) ** 2).sum() / (wo ** 2).sum())
    res["in_record_vs_orig"] = float(((wr - wo) ** 2).sum() / (wo ** 2).sum())
    res["target_vs_orig"] = float(((wt - wo) ** 2).sum() / (wo ** 2).sum())
except Exception as e:                                                # the decode check is a diagnostic: never blocks the chain
    res["decode_check_error"] = repr(e)
json.dump(res, open(f"{a.work}/result.json", "w")); open(f"{a.work}/DONE", "w").close()
print("REQUANT306", json.dumps(res), flush=True)
