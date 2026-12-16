"""mkpack381.py : the bench set's inputs in one directory (a mini checkpoint with the 13 weights, the Hessians, H_out files, the sign vectors),
to run bench381.sh on another box (dad1) without the 27B checkpoint. Run on box2 (needs the rxq package for the checkpoint reader)."""
import json, os, shutil, sys
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
from safetensors.torch import save_file
from rxq import quant
bs = json.load(open("/data/q27/w381/code/data/w380/bench-set.json"))
P = "/data/q27/w381/pack"
for d in ("ckpt", "hess", "hout"): os.makedirs(f"{P}/{d}", exist_ok=True)
ck = quant.Ckpt("/data/q27/models/qwen38-27b-bf16"); ts = {}
for t in bs["tensors"]:
    ts[t["key"] + ".weight"] = ck.get(t["key"] + ".weight").contiguous()
    for src, dst in ((t["hessian"], f"{P}/hess/{t['hname']}.safetensors"), (t["hout"], f"{P}/hout/{t['key']}.safetensors")):
        if not os.path.exists(dst): shutil.copy(src, dst)
save_file(ts, P + "/ckpt/model.safetensors")
print("ok", len(ts))
