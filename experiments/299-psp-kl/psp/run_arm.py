#!/usr/bin/env python3
"""run_arm.py MODE OUTDIR [--tensors SUBSTR,...] [--device N] -- the 2.50 mix's attention tensors (attn_K_2.50.tsv, each at its own K) through rxq's quant job (the
shipped settings, stamp 635bac02) with the psp encoder installed (MODE psp | vI) or not (off). Skips finished tensors (t-<key>.safetensors). Order: small first."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("--tensors", default=""); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--inputs", default="/data/w299/in"); ap.add_argument("--exclude", default="")
ap.add_argument("--tsv", default="attn_K_2.50.tsv")
a = ap.parse_args()
os.environ.setdefault("RXQ_DIAG", "0")
from rxq import engine, job, quant, config as C
import psp_hook
rows = [l.split("\t")[:2] for l in open(os.path.join(HERE, "..", a.tsv)) if not l.startswith("#") and l.strip()]
want = [t for t in a.tensors.split(",") if t]; skip = [t for t in a.exclude.split(",") if t]
fam_order = {"k_proj": 0, "v_proj": 1, "o_proj": 2, "q_proj": 3, "out_proj": 4, "in_proj_z": 5, "in_proj_qkv": 6}
rows = sorted(((k, float(K)) for k, K in rows if (not want or any(t in k for t in want)) and not any(t in k for t in skip)),
              key=lambda r: (fam_order[r[0].rsplit(".", 1)[1]], int(r[0].split(".layers.")[1].split(".")[0])))
if a.mode != "off":
    _setup = engine.setup
    def setup(device, *x, **k):
        Q = _setup(device, *x, **k); psp_hook.install(Q, a.mode, device); return Q
    engine.setup = setup
_qt = quant.quantize_tensor
def quantize_tensor(Q, ck, key, *x, **k):
    psp_hook.set_tag(key.replace("model.language_model.layers.", "L")); return _qt(Q, ck, key, *x, **k)
quant.quantize_tensor = quantize_tensor
cfg = C.load(None); st = C.settings_stamp(cfg)
os.makedirs(a.out, exist_ok=True)
os.environ["PSP_LOG"] = os.path.join(a.out, "psp.jsonl")
t0 = time.time()
for key, K in rows:
    if os.path.exists(os.path.join(a.out, f"t-{key}.safetensors")): continue
    spec = {"type": "rxq.quant", "version": 1, "level": f"w299-{a.mode}-K{K:g}", "K": K, "codebook": "mad", "seed_offset": 0, "keys": [key], "settings_stamp": st,
            "inputs": {"ckpt": f"{a.inputs}/ckpt", "hessians": f"{a.inputs}/hess", "hin": None, "wpre": None, "hout": f"{a.inputs}/hout"}}
    job.run_quant(spec, a.out, a.device, profile=False)
print(f"RUN_ARM DONE {a.mode} {len(rows)} tensors {time.time() - t0:.0f}s", flush=True)
