#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""requant323.py (w323: requant316.py with fam323 (any layer, --size picks the map)) TAG --level-in DIR --level-out DIR --work DIR [--params PARAMS.pt] [--swj SWJDIR] [--card N] (w316) -- re-encode the arm's tensor(s) of a level with the production quantizer
(requant306's recipe: `python -m rxq quant` with tools/pipeline config/v3.toml, level H_in = calib Hessians of the bf16 model, H_out blocks hout/bn1920, the tensor's own K = the
map214 rate of its container weight) and swap them into a copy of the level (LEVEL_OUT = LEVEL_IN with the arm's layer file rewritten, every other file symlinked).

Target: with --params, the freed master weights KEY:m of a qad316 checkpoint (fp32 -> bf16, the form of a checkpoint file); without, the ORIGINAL checkpoint weights (the zero arm:
a re-encode of the untouched weight; = the release's job output, used to check this pipeline against the shipped file).
The release's post passes that fold into svh after the job (settings post.*) are applied to the new tensors so that the swap is the shipped form:
  writers (o_proj, out_proj; C9 alpha -1 / 3): the job's c9-KEY file, svh *= c  (rxq.swj.apply_level's arithmetic: (svh.float() * c.float()).half());
  gate / up: swj (output scales fitted jointly through the SwiGLU on the frozen codes): the arm's tensor AND its pair partner (re-encoded plain from the ORIGINAL weight = the shipped codes) get the
  refitted scales from --swj SWJDIR/<name>/scales/KEY.safetensors (rxq.swjfit over the PLAIN re-encodes; the partner's svh therefore differs from the shipped file by the swj refit); without --swj
  the script stops after the jobs and writes WORK/lv-plain (the level with the PLAIN job tensors swapped = swjfit's source) and WORK/QDONE.
Output: WORK/result.json (per key: requant_rel_err = |decode - target|^2 / |target|^2, the same vs the original weight, the shipped record's own error vs the original, and the byte identity of
record / suh / svh against the level_in tensors), WORK/DONE, LEVEL_OUT. Restartable (job files are skipped when present)."""
import argparse, json, os, subprocess, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fam323

ap = argparse.ArgumentParser(); ap.add_argument("tag")
ap.add_argument("--level-in", required=True); ap.add_argument("--level-out", required=True); ap.add_argument("--work", required=True)
ap.add_argument("--params", default=None); ap.add_argument("--swj", default=None); ap.add_argument("--K", type=float, default=None)
ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16"); ap.add_argument("--hess", default="/data/q27/challenge/hessians/calib")
ap.add_argument("--hout", default="/data/q27/w210/hout/bn1920"); ap.add_argument("--size", default="2.50", help="w323: the shipped size whose map214 gives K")
ap.add_argument("--card", default="0")
ap.add_argument("--config", default=None, help="w343: rxq quant --config FILE (e.g. w309's iii_norefit cfg.toml = refit off); default: rxq's (v3.toml, refit on)")
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
if os.path.exists(f"{a.work}/DONE"): print("done already"); sys.exit(0)
arm = fam323.arm(a.tag, a.size); keys, layer, post = arm["keys"], arm["layer"], arm["post"]; partner = arm["partner"]     # partner: the other member of the gate / up swj pair
K = a.K or arm["K"]; assert K, "no K"
idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
w_orig = {}
for key in keys:
    with safe_open(f"{a.model}/{idx[key + '.weight']}", "pt") as f: w_orig[key] = f.get_tensor(key + ".weight")
for key in partner:
    with safe_open(f"{a.model}/{idx[key + '.weight']}", "pt") as f: w_orig[key] = f.get_tensor(key + ".weight")
ck = a.model; tgt = dict(w_orig)
if a.params:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad220")); import qad220  # noqa: F401  (params.pt pickles qad220.BK)
    z = torch.load(a.params, weights_only=False, map_location="cpu")["state"]
    ck = f"{a.work}/ckpt"; os.makedirs(ck, exist_ok=True); tens = {}
    for key in keys:
        W = z[key + ":m"].to(torch.bfloat16); assert W.shape == w_orig[key].shape, (key, W.shape, w_orig[key].shape)
        tens[key + ".weight"] = W.contiguous(); tgt[key] = W
    save_file(tens, f"{ck}/t.safetensors")
    json.dump({"weight_map": {k: "t.safetensors" for k in tens}}, open(f"{ck}/model.safetensors.index.json", "w"))
    del z
Q = "/data/q27"; CODE = os.path.normpath(os.path.join(HERE, "..", ".."))
t0 = time.time()
rocm = f"{Q}/venv/lib/python3.14/site-packages/_rocm_sdk_devel"
env = dict(os.environ, ROCR_VISIBLE_DEVICES=a.card, ROCM_HOME=rocm, ROCM_PATH=rocm, PYTORCH_ROCM_ARCH="gfx1201",
           TORCH_EXTENSIONS_DIR=f"{Q}/w323/build", EXL3_QT_OPTIMIZED="1", OMP_NUM_THREADS="4", MAX_JOBS="8", RXQ_RXM=CODE,
           RXQ_EXL3_SRC=f"{Q}/w250/stage/exl3/exllamav3/exllamav3_ext", RXQ_REFIT_CPU_FALLBACK="1",
           PYTHONPATH=f"{CODE}/tools/pipeline:{Q}/w250/stage/exl3:{Q}/w250/pylib", PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
env.pop("HIP_VISIBLE_DEVICES", None); env.pop("CUDA_VISIBLE_DEVICES", None)      # ROCR_VISIBLE_DEVICES alone picks the card (both set = indexed twice)
for key in keys:
    if os.path.exists(f"{a.work}/q/t-{key}.safetensors"): continue
    cmd = [sys.executable, "-m", "rxq", "quant", "--keys", key, "-K", repr(K) if K != int(K) else str(int(K)), "--ckpt", ck, "--hess", a.hess,
           "--hout", a.hout, "-o", f"{a.work}/q", "--device", "0", "--save-wq"] + (["--config", a.config] if a.config else [])
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env); assert r.returncode == 0, "rxq quant failed"
    assert os.path.exists(f"{a.work}/q/t-{key}.safetensors"), key
for key in partner:                                  # the pair's other member: the plain re-encode of its ORIGINAL weight (= the shipped codes; the swj source needs it plain), jobs in WORK/qp
    if os.path.exists(f"{a.work}/qp/t-{key}.safetensors"): continue
    cmd = [sys.executable, "-m", "rxq", "quant", "--keys", key, "-K", repr(K) if K != int(K) else str(int(K)), "--ckpt", a.model, "--hess", a.hess,
           "--hout", a.hout, "-o", f"{a.work}/qp", "--device", "0", "--save-wq"] + (["--config", a.config] if a.config else [])
    print(">>", " ".join(cmd), flush=True); r = subprocess.run(cmd, env=env); assert r.returncode == 0, "rxq quant (partner) failed"
tq = time.time() - t0
new = {key: load_file(f"{a.work}/q/t-{key}.safetensors") for key in keys}
for key in partner: new[key] = load_file(f"{a.work}/qp/t-{key}.safetensors")
for key in keys: print("t- file", key, {k.replace(key + ".", ""): (tuple(v.shape), str(v.dtype)) for k, v in new[key].items()}, flush=True)


def swap_level(lin, lout, tensors):
    """lout = lin with the layer file of the arm rewritten (tensors replaced by name); everything else symlinked to lin's real files"""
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
        assert old[k].dtype == v.dtype and old[k].shape == v.shape, (k, old[k].dtype, v.dtype, old[k].shape, v.shape)
        old[k] = v
    save_file(old, os.path.join(lout, lf + ".part"), metadata=md or {}); os.replace(os.path.join(lout, lf + ".part"), os.path.join(lout, lf))


def flat(d): return {k: v for key in keys + partner for k, v in d[key].items()}


if post == "swj" and not a.swj:
    swap_level(a.level_in, f"{a.work}/lv-plain", flat(new)); open(f"{a.work}/QDONE", "w").close()
    print("REQUANT316 jobs done, plain level in", f"{a.work}/lv-plain", f"({tq:.0f} s): run rxq.swjfit over it, then rerun with --swj", flush=True); sys.exit(0)

fin = {key: dict(new[key]) for key in keys + partner}; folded = {}
for key in keys + partner:
    if post == "c9":
        p = f"{a.work}/q/c9-{key}.safetensors"
        assert os.path.exists(p), f"{p}: no C9 file (the job computes it for writers)"
        with safe_open(p, "pt") as s: c = s.get_tensor("c")
        sv = fin[key][key + ".svh"]; assert c.shape == sv.shape and sv.dtype == torch.float16, (c.shape, sv.shape, sv.dtype)
        fin[key][key + ".svh"] = (sv.float() * c.float()).half(); folded[key] = "c9"
    elif post == "swj":
        p = f"{a.swj}/scales/{key}.safetensors"
        with safe_open(p, "pt") as s: c, r = s.get_tensor("c"), s.get_tensor("r")
        sv, su = fin[key][key + ".svh"], fin[key][key + ".suh"]; assert c.shape == sv.shape and r.shape == su.shape and sv.dtype == su.dtype == torch.float16
        fin[key][key + ".svh"] = (sv.float() * c.float()).half()
        if not bool((r == 1).all()): fin[key][key + ".suh"] = (su.float() * r.float()).half()
        folded[key] = "swj"
swap_level(a.level_in, a.level_out, flat(fin))

# checks: byte identity against the level_in tensors; decode error vs the target / the original weight (rxq.deq); the shipped record's own error for reference
for p in (os.path.join(HERE, "..", "..", "tools", "pipeline"),):
    if os.path.isdir(os.path.join(p, "rxq")): sys.path.insert(0, p); break
from rxq import deq
dev = "cuda"
res = {"tag": a.tag, "keys": keys, "K": K, "layer": layer, "from_params": bool(a.params), "post": post, "quant_s": round(tq, 1), "per_key": {}}
lv_in, lv_out = deq.Level(a.level_in, dev), deq.Level(a.level_out, dev)
for key in keys + partner:
    r = {"folded": folded.get(key)}
    try:
        wt = tgt[key].float().to(dev); wo = w_orig[key].float().to(dev); wn = lv_out.get(key); wr = lv_in.get(key)
        r["requant_rel_err"] = float(((wn - wt) ** 2).sum() / (wt ** 2).sum()); r["new_vs_orig"] = float(((wn - wo) ** 2).sum() / (wo ** 2).sum())
        r["in_record_vs_orig"] = float(((wr - wo) ** 2).sum() / (wo ** 2).sum()); r["target_vs_orig"] = float(((wt - wo) ** 2).sum() / (wo ** 2).sum())
        r["decode_vs_in_rel"] = float(((wn - wr) ** 2).sum() / (wr ** 2).sum())
    except Exception as e: r["decode_check_error"] = repr(e)       # a diagnostic: never blocks the chain
    for s in ("trellis", "suh", "svh"): r[f"{s}_identical_to_in"] = bool(torch.equal(lv_in.raw(key)[s], lv_out.raw(key)[s]))
    res["per_key"][key] = r
json.dump(res, open(f"{a.work}/result.json", "w")); open(f"{a.work}/DONE", "w").close()
print("REQUANT323", json.dumps(res), flush=True)
