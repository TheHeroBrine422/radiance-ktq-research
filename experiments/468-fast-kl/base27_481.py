#!/usr/bin/env python3
"""base27_481.py SPECS.json POINT.json OUT.json (box2, CPU): E_in / E_out of the 27B's scale-only changes from the ENCODER STATISTICS (H = sum x x' of calib, H_out diagonal of w210); no held-out rows exist for the 27B, so these are eval436's e_in / e_out, not the *_real ones.
Only svh may differ from the point (asserted): e_j = svh_j^2 a_j - 2 svh_j b_j + w_j as in base481.py.  Restartable per tensor (OUT.parts/)."""
import json, os, sys, time
import numpy as np
import torch
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = os.environ["ROCR_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/data/w400/vjp"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
from ktquant_vjp import levels  # noqa: E402
from safetensors import safe_open  # noqa: E402
from s481 import Stack  # noqa: E402
M, HI, HO = "/data/q27/models/qwen38-27b-bf16", "/data/q27/challenge/hessians/calib", "/data/q27/w210/hout/bn1920"
SUB = {"q_proj": "input", "k_proj": "input", "v_proj": "input", "in_proj_qkv": "input", "in_proj_z": "input", "o_proj": "self_attn.o_proj.input", "out_proj": "linear_attn.out_proj.input", "gate_proj": "post_attention.input", "up_proj": "post_attention.input", "down_proj": "mlp.down_proj.input"}


@torch.no_grad()
def main():
    specs = [dict(json.load(open(sys.argv[2])), name="root")] + json.load(open(sys.argv[1])); S = {s["name"]: Stack(s) for s in specs}; out = sys.argv[3]; os.makedirs(out + ".parts", exist_ok=True); R = S["root"]
    wm = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]; Hd = levels.hadamard128("cpu"); t0 = time.time(); last = None; keys = sorted((k[:-8] for k in R.levs[0].ix if k.endswith(".trellis")), key=lambda k: (int(k.split("layers.")[1].split(".")[0]), SUB[k.split(".")[-1]], k))
    for n, key in enumerate(keys):
        p = f"{out}.parts/{key}.json"
        if os.path.exists(p): continue
        hn = key.split("layers.")[0] + "layers." + key.split("layers.")[1].split(".")[0] + "." + SUB[key.split(".")[-1]]
        if hn != last:
            with safe_open(f"{HI}/{hn}.safetensors", "pt") as f: u = f.get_tensor("hessian_upper"); k = int(f.metadata()["k"]); N = float(f.metadata()["rows"])
            g = torch.zeros(k, k); iu = torch.triu_indices(k, k); g[iu[0], iu[1]] = u; g = (g + g.T - torch.diag(torch.diag(g))) / N; last = hn; del u, iu
        with safe_open(f"{M}/{wm[key + '.weight']}", "pt") as f: W = f.get_tensor(key + ".weight").float()
        with safe_open(f"{HO}/{key}.safetensors", "pt") as f: h = f.get_tensor("hout_diag").double() / N
        r = R.raw(key); K = r["trellis"].shape[2] / 16; m = levels.decode_hat(r["trellis"], K, R.levs[0].table); k, nn = m.shape; m = (Hd @ m.reshape(k // 128, 128, nn)).reshape(k, nn); A = ((m.reshape(k, nn // 128, 128) @ Hd).reshape(k, nn) * r["suh"].float()[:, None]).T
        assert A.shape == W.shape, (key, A.shape, W.shape)
        AG = A @ g; aa, bb, w = (AG * A).sum(1).double(), (AG * W).sum(1).double(), ((W @ g) * W).sum(1).double(); o = {}
        for name, st in S.items(): q = st.raw(key); assert torch.equal(q["suh"], r["suh"]), (name, key); c = q["svh"].double(); e = c * c * aa - 2 * c * bb + w; o[name] = [float(e.sum()), float((h * e).sum())]
        json.dump(o, open(p + ".part", "w")); os.replace(p + ".part", p)
        if n % 20 == 0: print(n, key, {x: round(100 * (o[x][1] / o["root"][1] - 1), 2) for x in list(o)[1:4]}, f"{time.time() - t0:.0f}s", flush=True)
    res = {n: {} for n in S}
    for key in keys:
        for n, v in json.load(open(f"{out}.parts/{key}.json")).items(): res[n][key] = v
    json.dump(res, open(out, "w")); print("done", flush=True)


main()
