#!/usr/bin/env python3
"""cmp380.py OURS_ROOT KTQ_ROOT OUT.jsonl [TAGS] -- our encoder's records (OURS_ROOT/K{K}/t-<key>.safetensors + log.jsonl) against ktquant's
(KTQ_ROOT/<tag>/r.k<K>.record.u32 / suh.f16 / svh.f16 + tool.jsonl), tensor by tensor and K by K.
Records: ours trellis int16 [kt, nt, 16K] = little-endian u32 words [kt, nt, 8K]; ktquant's u32 [nt, kt, 8K] (exl3i plane 1) -> transposed.
One JSON line a (tensor, K): words / tiles identical, suh / svh f16 bit-identical share and max relative difference, g_scale and proxies of both."""
import json, os, sys, glob
import numpy as np
from safetensors import safe_open
ours, ktq, outp = sys.argv[1:4]; only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
tags = {}
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensors380.txt")):
    if l.startswith("#") or not l.strip(): continue
    t, k, s = l.split(); tags[t] = (k, float(s))
def kn(K): return "%g" % K
out = open(outp, "a")
for tag, (key, sk) in tags.items():
    if only and tag not in only: continue
    tj = os.path.join(ktq, tag, "tool.jsonl")
    if not os.path.exists(tj): continue
    kr = {}
    for l in open(tj):
        r = json.loads(l)
        if "proxy_after_refit" in r: kr[kn(float(r["K"]))] = r
    for Ks, kj in kr.items():
        d = os.path.join(ours, f"K{Ks}")
        tf = os.path.join(d, f"t-{key}.safetensors")
        if not os.path.exists(tf): continue
        with safe_open(tf, "pt") as f:
            tr = f.get_tensor(key + ".trellis").numpy(); suh = f.get_tensor(key + ".suh").numpy().view(np.uint16); svh = f.get_tensor(key + ".svh").numpy().view(np.uint16)
        lj = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
        lj = next(r for r in lj if r["key"] == key)
        kt, nt, nw = tr.shape
        w_o = tr.view(np.uint16).astype(np.uint32); w_o = (w_o[..., 0::2] | (w_o[..., 1::2] << 16))          # [kt, nt, 8K] u32
        pre = os.path.join(ktq, tag, f"r.k{Ks}")
        w_k = np.fromfile(pre + ".record.u32", dtype=np.uint32).reshape(nt, kt, nw // 2).transpose(1, 0, 2)
        ks_ = np.fromfile(pre + ".suh.f16", dtype=np.uint16); kv_ = np.fromfile(pre + ".svh.f16", dtype=np.uint16)
        same_t = (w_o == w_k).all(-1)
        def fl(a, b):
            fa, fb = a.view(np.float16).astype(np.float64), b.view(np.float16).astype(np.float64)
            m = np.abs(fa) > 0
            return float(np.max(np.abs(fa - fb)[m] / np.abs(fa)[m])) if m.any() else 0.0, float(np.mean(a == b)), float(np.mean(np.sign(fa) == np.sign(fb)))
        su_d, su_s, su_sg = fl(suh, ks_); sv_d, sv_s, sv_sg = fl(svh, kv_)
        rec = {"tag": tag, "key": key, "K": Ks, "tiles": int(same_t.size), "tiles_identical": int(same_t.sum()), "tile_share": float(same_t.mean()),
               "words_identical_share": float((w_o == w_k).mean()),
               "suh_bits_identical": su_s, "suh_maxrel": su_d, "suh_sign_same": su_sg, "svh_bits_identical": sv_s, "svh_maxrel": sv_d, "svh_sign_same": sv_sg,
               "g_scale_ours": lj.get("g_scale"), "g_scale_ktq": kj["g_scale"],
               "proxy_ours": lj["proxy_err"], "proxy_ktq_after": kj["proxy_after_refit"], "proxy_ktq_record": kj["proxy_record"],
               "proxy2s_ours": lj.get("proxy_err_2s"), "proxy2s_ktq": kj.get("proxy_2s"), "ratio": lj["proxy_err"] / kj["proxy_after_refit"] if kj["proxy_after_refit"] else None,
               "wall_ours": lj["rxq"]["wall"], "block_order": bool(lj.get("block_order"))}
        ks_t = same_t.mean(1)                               # share of identical tiles per k-tile row; LDLQ runs from the last k-tile to the first
        rec["tile_share_last_kt"] = float(ks_t[-8:].mean()); rec["tile_share_first_kt"] = float(ks_t[:8].mean()); rec["tile_share_by_8ths"] = [float(x.mean()) for x in np.array_split(ks_t, 8)]
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"{tag:8s} K{Ks:6s} tiles {rec['tile_share']*100:6.2f}% words {rec['words_identical_share']*100:6.2f}%  suh {su_s*100:6.2f}% svh {sv_s*100:6.2f}%  g {lj.get('g_scale'):.7f} / {kj['g_scale']:.7f}  kt-last/first {rec['tile_share_last_kt']*100:5.1f}/{rec['tile_share_first_kt']*100:5.1f}%  proxy {lj['proxy_err']:.4e} / {kj['proxy_after_refit']:.4e} = {rec['ratio']:.4f}")
