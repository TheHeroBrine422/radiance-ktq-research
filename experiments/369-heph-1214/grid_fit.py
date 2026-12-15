#!/usr/bin/env python3
"""grid_fit.py LAYER EXPERT MAT OUT.jsonl -- phase 1 of w379: plain HEPH (h = 1) on one DS4.1-F-1214 routed-expert matrix (w1 / w3 / w2),
one jsonl line per K in W379_KS (default 2,2.5,3,3.5; L = W379_L, default 12; codebook seed W379_SEED, default 1). Finished K are skipped.

Source = the checkpoint's MXFP4 codes: z = E2M1 atoms from the nibbles (low nibble = even input index, as w211's verified dequantizer),
scale = the e8m0 byte of each 1x32 group. Sequences = 64 consecutive weights of one row (two 32-groups), tail-biting (heph.c). All rows.
Metrics: frac_exact (decoded value == source value), miss distance in atom steps on the 15-value signed E2M1 ladder (-6 .. 6), share of
misses that flip the sign, miss rate by source magnitude, rel_z = sum (c - z)^2 / sum z^2 (the h = 1 Viterbi objective, z domain),
rel_w = |W - What|^2 / |W|^2 in the original domain (diag-H error with h = 1), bpw = K + Huffman-coded exponent deltas,
tb_gap_rel = (tail-biting cost - free-boundary cost) / tail-biting cost (upper bound on what the approximate two-pass seam solver loses).
"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import heph

CKPT = os.environ.get("W379_CKPT", "/hero/q27/ds41-1214/model")
T = 64
LADDER = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def key_file(key):
    idx = os.path.join(CKPT, "model.safetensors.index.json")
    if os.path.exists(idx): return os.path.join(CKPT, json.load(open(idx))["weight_map"][key])
    from safetensors import safe_open
    for f in sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors"))):     # rsync writes dot-prefixed temp files: only finished shards match
        with safe_open(f, "np") as h:
            if key in h.keys(): return f
    raise KeyError(key)


def load_codes(layer, e, mat):
    from safetensors import safe_open
    k = f"layers.{layer}.ffn.experts.{e}.{mat}"
    with safe_open(key_file(k + ".weight"), "pt") as h:
        import torch
        u = h.get_tensor(k + ".weight").view(torch.uint8).numpy(); E = h.get_tensor(k + ".scale").view(torch.uint8).numpy()
    z = np.stack([heph.FP4_TABLE[u & 0x0F], heph.FP4_TABLE[u >> 4]], axis=-1).reshape(u.shape[0], -1)
    assert z.shape[1] == E.shape[1] * 32 and (E != 255).all()
    return z, E


def metrics(z, cw, sg_el):
    miss = cw != z
    iz = np.searchsorted(LADDER, z); ic = np.searchsorted(LADDER, cw)
    dist = np.abs(ic - iz)[miss]
    flip = ((z * cw) < 0)[miss]
    mz = np.abs(z)
    by_mag = {str(float(m)): [float(miss[mz == m].mean()) if (mz == m).any() else None, float((mz == m).mean())] for m in heph.MAGS}
    Dw = (cw.astype(np.float64) - z) * sg_el; W = z.astype(np.float64) * sg_el
    nm = max(int(miss.sum()), 1)
    return {"frac_exact": float(1 - miss.mean()), "miss_rate": float(miss.mean()),
            "miss_dist_mean": float(dist.mean()) if dist.size else 0.0,
            "miss_dist_hist": {"1": int((dist == 1).sum()) / nm, "2": int((dist == 2).sum()) / nm, "3": int((dist == 3).sum()) / nm,
                               "4+": int((dist >= 4).sum()) / nm},
            "miss_sign_flip": float(flip.mean()) if flip.size else 0.0,
            "miss_by_mag": by_mag,
            "rel_z": float(((cw.astype(np.float64) - z) ** 2).sum() / (z.astype(np.float64) ** 2).sum()),
            "rel_w": float((Dw ** 2).sum() / (W ** 2).sum())}


def main():
    layer, e, mat, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    Ks = [float(k) for k in os.environ.get("W379_KS", "2,2.5,3,3.5").split(",")]
    L = int(os.environ.get("W379_L", "12")); seed = int(os.environ.get("W379_SEED", "1"))
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r["K"], r["L"], r["seed"]))
    todo = [K for K in Ks if (K, L, seed) not in done]
    if not todo: return
    t0 = time.time()
    z, E = load_codes(layer, e, mat); N, Kd = z.shape
    ec = heph.exponent_cost(E)
    sg_el = np.repeat(np.ldexp(1.0, E.astype(np.int32) - 127), 32, axis=1)
    wt = np.ones((N * Kd // T, T), dtype=np.float32)
    t_setup = time.time() - t0
    for K in todo:
        t1 = time.time()
        fc = np.empty(wt.shape[0], dtype=np.float32)
        cw, _, sc, bad, cb, kk = heph.encode(z.reshape(-1, T), wt, K, L, T, seed, free_cost=fc)
        t_enc = time.time() - t1
        cw = cw.reshape(N, Kd)
        assert np.isin(np.abs(cw), heph.MAGS).all()
        rec = {"layer": layer, "e": e, "mat": mat, "K": K, "L": L, "seed": seed, "T": T, "N": N, "Kd": Kd, "variant": "h1",
               "bpw": K + ec["huff_bpw"], "exp": ec,
               "tb_gap_rel": float((sc.astype(np.float64) - fc).sum() / max(float(sc.astype(np.float64).sum()), 1e-30)), "bad_seq": int(bad), "enc_sec": round(t_enc, 2),
               "us_per_weight": 1e6 * t_enc / (N * Kd), "setup_sec": round(t_setup, 1), **metrics(z, cw, sg_el)}
        if K == todo[0]: rec["src_mag_share"] = {str(float(m)): float((np.abs(z) == m).mean()) for m in heph.MAGS}
        print(json.dumps(rec), flush=True)
        with open(out + ".part", "w") as fh:
            if os.path.exists(out): fh.write(open(out).read())
            fh.write(json.dumps(rec) + "\n")
        os.replace(out + ".part", out)


if __name__ == "__main__": main()
