#!/usr/bin/env python3
"""analyze1.py ROOT HOUT OUT.json -- stage 1: per-tensor decoded-weight error of the arms n = 1 (control), 4, 16 from the jobs' rowerr files
(per output row: err = e H_in e^T, ref = w H_in w^T, e = original - decoded f16 weight): hproxy_in = sum err / sum ref; hproxy_2s = the same rows weighted
by the output-Hessian diagonal (hout_diag, the production objective without its off-diagonal block terms); log.jsonl's proxy_err (regularised
domain, before the refit's rescale) and proxy_err_2s too. Paired per tensor: ratio arm / control; geometric mean + 90 % bootstrap CI over tensors
(and over tensors x 3 resamples of nothing else: the tensors are the unit), median, count < 1."""
import glob, json, os, sys
import numpy as np
from safetensors import safe_open
root, hout, outp = sys.argv[1:4]
rng = np.random.default_rng(0)
def akey(a): n, _, so = a.partition("s"); return (int(n), int(so or 0))
arms = sorted((os.path.basename(p)[1:] for p in glob.glob(f"{root}/n[0-9]*") if os.path.isdir(p)), key=akey)
rows = {}
for n in arms:
    log = {}
    for l in open(f"{root}/n{n}/log.jsonl"):
        r = json.loads(l); log[r["key"]] = r
    for p in glob.glob(f"{root}/n{n}/wq/*.rowerr.npz"):
        key = os.path.basename(p)[:-len(".rowerr.npz")]
        z = np.load(p); err, ref = z["err"], z["ref"]
        with safe_open(f"{hout}/{key}.safetensors", "pt") as f: h = f.get_tensor("hout_diag").double().numpy()
        r = log[key]
        rows.setdefault(key, {})[n] = {"K": r["K"], "hin": float(err.sum() / ref.sum()), "h2s": float((h * err).sum() / (h * ref).sum()),
                                       "proxy": r["proxy_err"], "proxy_2s": r.get("proxy_err_2s"), "s": r["rxq"]["wall"], "rows": int(err.shape[0])}
out = {"arms": arms, "tensors": rows, "summary": {}}
def boot(x):
    x = np.log(np.asarray(x)); g = np.exp(x.mean())
    bs = [np.exp(rng.choice(x, len(x)).mean()) for _ in range(4000)]
    return float(g), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
for n in arms:
    if n == "1": continue
    keys = [k for k, v in rows.items() if "1" in v and n in v]
    for m in ("hin", "h2s", "proxy"):
        r = [rows[k][n][m] / rows[k]["1"][m] for k in keys]
        g, lo, hi = boot(r)
        out["summary"][f"n{n}/n1 {m}"] = {"tensors": len(keys), "geomean": g, "ci90": [lo, hi], "median": float(np.median(r)), "n_below_1": int(sum(x < 1 for x in r))}
FAM = (("self_attn.q_proj", "attn_qg"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_output"),
       ("linear_attn.in_proj_qkv", "ssm_qkv"), ("linear_attn.in_proj_z", "ssm_z"), ("linear_attn.out_proj", "ssm_out"),
       ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"))
fam = lambda k: next(f for sfx, f in FAM if k.endswith(sfx))
out["family"] = {}
for n in arms:
    if n == "1": continue
    for f in sorted({fam(k) for k in rows}):
        keys = [k for k in rows if fam(k) == f and "1" in rows[k] and n in rows[k]]
        if not keys: continue
        r = [rows[k][n]["hin"] / rows[k]["1"]["hin"] for k in keys]
        out["family"][f"{n}/{f}"] = {"tensors": len(keys), "geomean_hin": float(np.exp(np.mean(np.log(r)))), "min": float(min(r)), "max": float(max(r))}
# the two-draw view: arms 4s1 / 1s1 are the second draw of the same comparison; 1s1 / 1 = how far two independent encodes of one tensor are apart (the noise floor)
if "1s1" in arms:
    keys = [k for k in rows if "1" in rows[k] and "1s1" in rows[k]]
    r = [rows[k]["1s1"]["hin"] / rows[k]["1"]["hin"] for k in keys]
    out["noise_floor_1s1_vs_1"] = {"tensors": len(keys), "ratios": r, "abs_log_mean": float(np.mean(np.abs(np.log(r)))), "geomean": float(np.exp(np.mean(np.log(r))))}
json.dump(out, open(outp, "w"), indent=1)
print(f"{'tensor':46s} {'K':>5s} " + " ".join(f"{'hin n'+n:>10s}" for n in arms) + "   ratios to n1 (hin)  |  (h2s)")
for k in sorted(rows, key=lambda k: k.split("layers.")[1]):
    v = rows[k]; s = k.split("layers.")[1]
    print(f"{s:46s} {v[arms[0]]['K']:5.3f} " + " ".join(f"{v[n]['hin']:10.4e}" if n in v else f"{'-':>10s}" for n in arms)
          + "   " + " ".join(f"{v[n]['hin'] / v['1']['hin']:.4f}" if n in v and "1" in v else "  -   " for n in arms if n != "1")
          + "  |  " + " ".join(f"{v[n]['h2s'] / v['1']['h2s']:.4f}" if n in v and "1" in v else "  -   " for n in arms if n != "1"))
for k, v in out["summary"].items(): print(k, json.dumps(v))
for k, v in out["family"].items(): print("family", k, json.dumps(v))
if "noise_floor_1s1_vs_1" in out: print("noise floor (1s1 / 1, hin):", json.dumps(out["noise_floor_1s1_vs_1"]))
if "1s1" in arms and "4s1" in arms:
    keys = [k for k in rows if "1s1" in rows[k] and "4s1" in rows[k]]
    r = [rows[k]["4s1"]["hin"] / rows[k]["1s1"]["hin"] for k in keys]; g, lo, hi = boot(r)
    print("second draw 4s1 / 1s1 (hin):", json.dumps({"tensors": len(keys), "geomean": g, "ci90": [lo, hi], "n_below_1": int(sum(x < 1 for x in r))}))
    out["second_draw"] = {"tensors": len(keys), "geomean": g, "ci90": [lo, hi], "ratios": r}
    json.dump(out, open(outp, "w"), indent=1)
