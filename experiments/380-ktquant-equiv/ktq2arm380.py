#!/usr/bin/env python3
"""ktq2arm380.py KTQDIR ARMDIR [--seed-offset 1] -- ktquant's trunk records (ktqtrunk380.py) -> an arm dir in w367's layout: ARMDIR/q/t-<key>.safetensors (<key>.suh / .svh / .trellis int16 [kt, nt, 16 K] /
.mul1 marker, as rxq quant writes them; record u32 [nt, kt, 8 K] transposed, little-endian u32 pairs = int16 pairs) and, for the writers with a C9 alpha, ARMDIR/q/c9-<key>.safetensors from our rxq.post.c9_tensor
on the decoded record (rxq's own C9, the same call as the quant job's), so assemble367.py / swj323.sh / the reads run unchanged."""
import json, os, sys, time
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file
from rxq import qwen35, config as C, post, quant
kd, arm = sys.argv[1], sys.argv[2]   # --partial: only the tensors ktqtrunk380.py has finished (test)
q = f"{arm}/q"; os.makedirs(q, exist_ok=True)
cfg = C.load(None); mad = C.mad_params(cfg); e_clip = cfg["post"]["c9"]["e_clip"]
mp = json.load(open("/data/q27/w214/lv/2.50/map214.json"))["weights"]
CONT = {"attn_qg": "attn_qg", "attn_k": "attn_k", "attn_v": "attn_v", "attn_output": "attn_output", "ssm_qkv": "ssm_qkv", "ssm_z": "ssm_z", "ssm_out": "ssm_out",
        "ffn_gate": "ffn_gate_up", "ffn_up": "ffn_gate_up", "ffn_down": "ffn_down"}
ck = quant.Ckpt("/data/q27/models/qwen38-27b-bf16"); dev = torch.device("cuda", 0)
ref = "/data/q27/w367/arms/QC/q"                                   # a marker value to copy (.mul1)
for key in qwen35.trunk_keys(64):
    l = qwen35.layer_of(key); fam = qwen35.family(key); K = mp[f"blk.{l}.{CONT[fam]}.weight"]["rate"]; Ks = "%g" % K
    tf = f"{q}/t-{key}.safetensors"
    if os.path.exists(tf): continue
    d = f"{kd}/{key}"
    if "--partial" in sys.argv and not os.path.exists(f"{d}/done"): continue
    assert os.path.exists(f"{d}/done"), f"{key}: ktquant record missing"
    suh = torch.from_numpy(np.fromfile(f"{d}/r.k{Ks}.suh.f16", dtype=np.uint16).view(np.int16).copy()).view(torch.float16)
    svh = torch.from_numpy(np.fromfile(f"{d}/r.k{Ks}.svh.f16", dtype=np.uint16).view(np.int16).copy()).view(torch.float16)
    rec = np.fromfile(f"{d}/r.k{Ks}.record.u32", dtype=np.uint32)
    nt, kt, nw = svh.numel() // 16, suh.numel() // 16, int(round(8 * K))
    tr = np.ascontiguousarray(rec.reshape(nt, kt, nw).transpose(1, 0, 2)).view(np.int16).reshape(kt, nt, 2 * nw)
    with safe_open(f"{ref}/t-{key}.safetensors", "pt") as f: mul1 = f.get_tensor(f"{key}.mul1"); md = f.metadata()
    tensors = {f"{key}.mul1": mul1, f"{key}.suh": suh, f"{key}.svh": svh, f"{key}.trellis": torch.from_numpy(tr)}
    md = dict(md, rxq_code="ktquant-c7c74eb", level=f"K{Ks}", K=Ks)
    al = C.c9_injob(cfg, key)
    if al is not None:
        _, _, _, hname, _ = qwen35.locate(key)
        c, c9rec = post.c9_tensor(tensors, key, "mad", ck.get(key + ".weight"), f"/data/q27/challenge/hessians/calib/{hname}.safetensors", al, e_clip, dev, mad=mad)
        save_file(post.c9_file(c, suh.numel()), f"{q}/c9-{key}.safetensors", metadata=dict(md, c9=str(al)))
        md["c9"] = str(al)
    save_file(tensors, tf + ".part", metadata=md); os.replace(tf + ".part", tf)
    print(key, Ks, flush=True)
print("KTQ2ARM DONE")
