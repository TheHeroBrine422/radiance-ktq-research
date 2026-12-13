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
arms = sorted(int(os.path.basename(p)[1:]) for p in glob.glob(f"{root}/n[0-9]*") if os.path.isdir(p))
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
                                       "proxy": r["proxy_err"], "proxy_2s": r.get("proxy_err_2s"), "s": r["rxq"]["wall"], "tiles": int(err.shape[0] * 0 + 0)}
out = {"arms": arms, "tensors": rows, "summary": {}}
def boot(x):
    x = np.log(np.asarray(x)); g = np.exp(x.mean())
    bs = [np.exp(rng.choice(x, len(x)).mean()) for _ in range(4000)]
    return float(g), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
for n in arms:
    if n == 1: continue
    keys = [k for k, v in rows.items() if 1 in v and n in v]
    for m in ("hin", "h2s", "proxy"):
        r = [rows[k][n][m] / rows[k][1][m] for k in keys]
        g, lo, hi = boot(r)
        out["summary"][f"n{n}/n1 {m}"] = {"tensors": len(keys), "geomean": g, "ci90": [lo, hi], "median": float(np.median(r)), "n_below_1": int(sum(x < 1 for x in r))}
json.dump(out, open(outp, "w"), indent=1)
print(f"{'tensor':46s} {'K':>5s} " + " ".join(f"{'hin n=%d'%n:>10s}" for n in arms) + "   n4/n1  n16/n1  (hin)  |  h2s ratios")
for k in sorted(rows, key=lambda k: k.split("layers.")[1]):
    v = rows[k]; s = k.split("layers.")[1]
    print(f"{s:46s} {v[arms[0]]['K']:5.3f} " + " ".join(f"{v[n]['hin']:10.4e}" if n in v else f"{'-':>10s}" for n in arms)
          + "   " + " ".join(f"{v[n]['hin'] / v[1]['hin']:.4f}" if n in v and 1 in v else "  -   " for n in arms if n != 1)
          + "  |  " + " ".join(f"{v[n]['h2s'] / v[1]['h2s']:.4f}" if n in v and 1 in v else "  -   " for n in arms if n != 1))
for k, v in out["summary"].items(): print(k, json.dumps(v))
