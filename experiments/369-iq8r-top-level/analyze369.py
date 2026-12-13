#!/usr/bin/env python3
"""analyze369.py ROOT HOUT OUT.json [DRAW2_ROOT] -- per-tensor decoded-weight error of the arms (w361's measure: err = e H_in e^T, ref = w H_in w^T per
output row, e = original - decoded f16 weight after the refit; hin = sum err / sum ref; h2s = rows weighted by the H_out diagonal).

Trellis arms tK (mad, K = 6 / 6.5 / 7 / 7.5 / 8) give each tensor an error-vs-bits curve; every int8 arm (i8, i8tmse, i8ob128, i8col, i8g128) is read
  (a) as the ratio to the trellis at K8 (equal code bytes; the int8 arm's scale overhead is listed) and to T7 / T7.5,
  (b) as its trellis-equivalent rate K_eq: the K where the tensor's own trellis curve (piecewise linear in ln error) reaches the int8
      arm's error -- beyond T8 extrapolated with the T7.5 -> T8 slope (flagged) -- and bits_saved = K_eq - the int8 arm's bits a weight
      (i8 / i8tmse / i8ob128 8 (their steps fold into svh), i8col 8 + 32 / k, i8g128 8 + 16 / 128: one bf16 / f16 scale a 128 inputs).
Unit = tensor; geomean ratio / mean K_eq with a 90 % tensor bootstrap CI. Also the trellis's own slope (ln error per bit) per segment."""
import glob, json, os, sys
import numpy as np
from safetensors import safe_open
root, hout, outp = sys.argv[1:4]
rng = np.random.default_rng(0)
TK = {"t6": 6.0, "t6.5": 6.5, "t7": 7.0, "t7.5": 7.5, "t8": 8.0}
I8 = ("i8", "i8tmse", "i8ob128", "i8col", "i8g128", "i7", "i7g128", "i6", "i6g128", "sgptq", "srtn")
FAM = (("self_attn.q_proj", "attn_qg"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_output"),
       ("linear_attn.in_proj_qkv", "ssm_qkv"), ("linear_attn.in_proj_z", "ssm_z"), ("linear_attn.out_proj", "ssm_out"),
       ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"))
fam = lambda k: next(f for sfx, f in FAM if k.endswith(sfx))


def load(root):
    rows = {}
    for d in sorted(glob.glob(f"{root}/*/log.jsonl")):
        arm = os.path.basename(os.path.dirname(d))
        log = {}
        for l in open(d):
            r = json.loads(l); log[r["key"]] = r
        for p in glob.glob(f"{root}/{arm}/wq/*.rowerr.npz"):
            key = os.path.basename(p)[:-len(".rowerr.npz")]
            z = np.load(p); err, ref = z["err"], z["ref"]
            with safe_open(f"{hout}/{key}.safetensors", "pt") as f: h = f.get_tensor("hout_diag").double().numpy()
            r = log[key]
            rows.setdefault(key, {})[arm] = {"hin": float(err.sum() / ref.sum()), "h2s": float((h * err).sum() / (h * ref).sum()),
                                             "proxy": r["proxy_err"], "s": r["rxq"]["wall"], "rows": int(err.shape[0])}
    return rows


def boot(x, log=True):
    x = np.asarray(x, dtype=float); y = np.log(x) if log else x
    f = (lambda v: float(np.exp(v.mean()))) if log else (lambda v: float(v.mean()))
    bs = [f(rng.choice(y, len(y))) for _ in range(4000)]
    return f(y), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


def k_eq(curve, e):
    """curve [(K, err)] ascending K (error falls); -> (K at which the curve reaches e, extrapolated?)"""
    K = np.array([c[0] for c in curve]); L = np.log([c[1] for c in curve]); le = np.log(e)
    if le >= L[0]:                                      # worse than the lowest trellis arm: extrapolate down with the first slope
        s = (L[1] - L[0]) / (K[1] - K[0]); return float(K[0] + (le - L[0]) / s), True
    for i in range(len(K) - 1):
        if L[i] >= le >= L[i + 1]:
            return float(K[i] + (le - L[i]) / (L[i + 1] - L[i]) * (K[i + 1] - K[i])), False
    s = (L[-1] - L[-2]) / (K[-1] - K[-2]); return float(K[-1] + (le - L[-1]) / s), True


rows = load(root)
KIN = {}
for k in rows:                                          # input features k (the suh length) for i8col's 32 / k
    for a in rows[k]:
        p = f"{root}/{a}/t-{k}.safetensors"
        if os.path.exists(p):
            with safe_open(p, "pt") as f: KIN[k] = int(f.get_slice(f"{k}.suh").get_shape()[0]); break
BITS = {"i8": lambda k: 8.0, "i8tmse": lambda k: 8.0, "i8ob128": lambda k: 8.0, "i8col": lambda k: 8.0 + 32.0 / KIN[k], "i8g128": lambda k: 8.0 + 16.0 / 128,
        "i7": lambda k: 7.0, "i7g128": lambda k: 7.0 + 16.0 / 128, "i6": lambda k: 6.0, "i6g128": lambda k: 6.0 + 16.0 / 128,
        "sgptq": lambda k: 8.0 + 16.0 / 128, "srtn": lambda k: 8.0 + 16.0 / 128}
out = {"tensors": rows, "summary": {}, "family": {}, "keq": {}}
for m in ("hin", "h2s"):
    for a in I8:
        keys = [k for k in rows if a in rows[k]]
        if not keys: continue
        for ref in ("t8", "t7.5", "t7", "t6.5", "t6"):
            kk = [k for k in keys if ref in rows[k]]
            if not kk: continue
            r = [rows[k][a][m] / rows[k][ref][m] for k in kk]
            g, lo, hi = boot(r)
            out["summary"][f"{a}/{ref} {m}"] = {"tensors": len(kk), "geomean": g, "ci90": [lo, hi], "min": float(min(r)), "max": float(max(r)), "n_below_1": int(sum(x < 1 for x in r))}
        kk = [k for k in keys if all(t in rows[k] for t in TK)]
        ke, ex, saved = [], [], []
        for k in kk:
            curve = sorted((TK[t], rows[k][t][m]) for t in TK)
            q, x = k_eq(curve, rows[k][a][m])
            ke.append(q); ex.append(x); saved.append(q - BITS[a](k))
        if kk:
            g, lo, hi = boot(ke, log=False); gs, los, his = boot(saved, log=False)
            out["keq"][f"{a} {m}"] = {"tensors": len(kk), "mean_keq": g, "ci90": [lo, hi], "mean_bits_saved_vs_trellis": gs, "bits_saved_ci90": [los, his],
                                      "extrapolated": int(sum(ex)), "per_tensor": dict(zip(kk, ke))}
    # the trellis's own slope (ln error per bit) per segment
    for t0, t1 in (("t6", "t6.5"), ("t6.5", "t7"), ("t7", "t7.5"), ("t7.5", "t8")):
        kk = [k for k in rows if t0 in rows[k] and t1 in rows[k]]
        if kk:
            s = [np.log(rows[k][t1][m] / rows[k][t0][m]) / (TK[t1] - TK[t0]) for k in kk]
            out["summary"][f"slope {t0}->{t1} {m}"] = {"tensors": len(kk), "mean_ln_per_bit": float(np.mean(s)), "min": float(min(s)), "max": float(max(s))}
for a in I8:
    for f in sorted({fam(k) for k in rows}):
        kk = [k for k in rows if fam(k) == f and a in rows[k] and "t8" in rows[k]]
        if kk:
            r = [rows[k][a]["hin"] / rows[k]["t8"]["hin"] for k in kk]
            out["family"][f"{a}/t8 {f}"] = {"tensors": len(kk), "geomean_hin": float(np.exp(np.mean(np.log(r)))), "min": float(min(r)), "max": float(max(r))}
json.dump(out, open(outp, "w"), indent=1)
arms = [a for a in list(TK) + list(I8) if any(a in v for v in rows.values())]
print(f"{'tensor':38s} " + " ".join(f"{a:>9s}" for a in arms) + "   (hin)   K_eq: " + " ".join(I8))
for k in sorted(rows, key=lambda k: k.split("layers.")[1]):
    v = rows[k]
    keqs = " ".join(f"{out['keq'].get(a + ' hin', {}).get('per_tensor', {}).get(k, float('nan')):6.3f}" for a in I8)
    print(f"{k.split('layers.')[1]:38s} " + " ".join(f"{v[a]['hin']:9.3e}" if a in v else f"{'-':>9s}" for a in arms) + "   " + keqs)
for k, v in out["summary"].items(): print(k, json.dumps(v))
for k, v in out["keq"].items(): print("K_eq", k, json.dumps({x: y for x, y in v.items() if x != "per_tensor"}))
for k, v in out["family"].items(): print("family", k, json.dumps(v))
