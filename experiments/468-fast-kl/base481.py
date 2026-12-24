#!/usr/bin/env python3
"""base481.py SPECS.json OUT.json [--levels a,b] (box2, CPU, 8 threads): the E_in / E_out baseline (eval436's e_in_real / e_out_real: held-out tap rows, H_out diagonal) of levels that share codes and differ in scales.
Per tensor and distinct suh: rows of A = W_q without svh give a = diag(A G A'), b = diag(A G W'), w = diag(W G W') with G = X'X / rows; then e_j = svh_j^2 a_j - 2 svh_j b_j + w_j is exact for every svh, so 80 levels cost about one."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "/data/w400/vjp"); sys.path.insert(0, "/data/w436/tools")
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HIP_VISIBLE_DEVICES"] = ""; os.environ["ROCR_VISIBLE_DEVICES"] = ""
import eval436 as E  # noqa: E402
E.DEV = torch.device("cpu")
from encode436 import hname, keys_of  # noqa: E402
from ktquant_vjp import levels  # noqa: E402
from s481 import Stack  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("specs"); ap.add_argument("out"); ap.add_argument("--levels"); a = ap.parse_args(); torch.set_num_threads(8)
    specs = [s for s in json.load(open(a.specs)) if not a.levels or s["name"] in a.levels.split(",")]; S = {s["name"]: Stack(s) for s in specs}
    lp, keys = keys_of(); res = {n: {} for n in S}; G = {}; t0 = time.time(); H = levels.hadamard128("cpu")
    for layer, sub, key in keys:
        hn = hname(lp, layer, sub)
        if hn not in G:
            G.clear(); X = E.taps(hn); G[hn] = (X.double().T @ X.double() / X.shape[0]).float()
            from safetensors import safe_open
            with safe_open(f"{E.HIN}/{hn}.safetensors", "pt") as f: N = float(f.metadata()["rows"])
        g = G[hn]; W = E.ckpt_weights([key])[key].float(); w = ((W @ g) * W).sum(1).double(); h = E.load_hout(key, N).double(); code, stat = {}, {}
        for n, st in S.items():
            r = st.raw(key); src = st.src(key)
            if src not in code:
                K = r["trellis"].shape[2] / 16; m = levels.decode_hat(r["trellis"], K, st.table_cpu if hasattr(st, "table_cpu") else st.levs[0].table); k, nn = m.shape
                m = (H @ m.reshape(k // 128, 128, nn)).reshape(k, nn); code[src] = (m.reshape(k, nn // 128, 128) @ H).reshape(k, nn)
            kk = (src, r["suh"].numpy().tobytes())
            if kk not in stat: A = (code[src] * r["suh"].float()[:, None]).T; AG = A @ g; stat[kk] = ((AG * A).sum(1).double(), (AG * W).sum(1).double())
            aa, bb = stat[kk]; c = r["svh"].double(); e = c * c * aa - 2 * c * bb + w; res[n][key] = [float(e.sum()), float((h * e).sum())]
        print(layer, sub, len(stat), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out + ".part", "w")); os.replace(a.out + ".part", a.out)


main()
