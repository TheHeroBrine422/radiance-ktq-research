#!/usr/bin/env python3
"""analyze365.py ROOT HOUT OUT.json SET [SET..] -- per-tensor decoded-weight error of the arms of each SET (ROOT/<set>/<arm>/: a = mad control, b = global Lloyd table,
c1 c2 c3 = per-tensor table after 1 / 2 / 3 encode -> refit rounds) from the jobs' rowerr files (per output row: err = e H_in e^T, ref = w H_in w^T,
e = original - decoded f16 weight, after the production refit and C9): hin = sum err / sum ref; h2s = the same rows weighted by the output-Hessian diagonal.
Paired per tensor, ratio arm / a; geometric mean + 90 % tensor-bootstrap CI, count below 1, median; per family. Table movement from ROOT/<set>/tabs/*.npz."""
import glob, json, os, sys
import numpy as np
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tab365
root, hout, outp = sys.argv[1:4]; sets = sys.argv[4:]
rng = np.random.default_rng(0)
FAM = (("self_attn.q_proj", "attn_qg"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_output"),
       ("linear_attn.in_proj_qkv", "ssm_qkv"), ("linear_attn.in_proj_z", "ssm_z"), ("linear_attn.out_proj", "ssm_out"),
       ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"))
fam = lambda k: next(f for sfx, f in FAM if k.endswith(sfx))
short = lambda k: k.split("layers.")[1]
ARMS = ("a", "b", "c1", "c2", "c3", "f1", "f2", "c1regrid")


def boot(r):
    x = np.log(np.asarray(r)); g = float(np.exp(x.mean()))
    if len(x) < 2: return g, g, g
    bs = [np.exp(rng.choice(x, len(x)).mean()) for _ in range(4000)]
    return g, float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


def load_arm(d):
    out = {}
    if not os.path.exists(f"{d}/log.jsonl"): return out
    log = {}
    for l in open(f"{d}/log.jsonl"):
        r = json.loads(l); log[r["key"]] = r
    for p in glob.glob(f"{d}/wq/*.rowerr.npz"):
        key = os.path.basename(p)[:-len(".rowerr.npz")]
        if not os.path.exists(f"{d}/ok/{key}") and os.path.isdir(f"{d}/ok"): continue      # unfinished pass
        z = np.load(p); err, ref = z["err"], z["ref"]
        with safe_open(f"{hout}/{key}.safetensors", "pt") as f: h = f.get_tensor("hout_diag").double().numpy()
        out[key] = {"K": log[key]["K"], "hin": float(err.sum() / ref.sum()), "h2s": float((h * err).sum() / (h * ref).sum()), "g_scale": log[key].get("g_scale")}
    return out


res = {}
for S in sets:
    arms = {a: load_arm(f"{root}/{S}/{a}") for a in ARMS}
    arms = {a: v for a, v in arms.items() if v}
    keys = sorted(arms["a"], key=lambda k: (int(k.split("layers.")[1].split(".")[0]), k))
    R = {"tensors": {}, "summary": {}, "family": {}, "tables": {}}
    for k in keys:
        R["tensors"][short(k)] = {"K": arms["a"][k]["K"], **{a: arms[a][k] for a in arms if k in arms[a]}}
    for a in arms:
        if a == "a": continue
        for m in ("hin", "h2s"):
            ks = [k for k in keys if k in arms[a]]
            r = [arms[a][k][m] / arms["a"][k][m] for k in ks]
            g, lo, hi = boot(r)
            R["summary"][f"{a}/a {m}"] = {"tensors": len(ks), "geomean": g, "ci90": [lo, hi], "median": float(np.median(r)), "n_below_1": int(sum(x < 1 for x in r)), "min": min(r), "max": max(r)}
        for f in sorted({fam(k) for k in keys}):
            ks = [k for k in keys if fam(k) == f and k in arms[a]]
            if ks:
                r = [arms[a][k]["hin"] / arms["a"][k]["hin"] for k in ks]
                R["family"][f"{a}/{f}"] = {"tensors": len(ks), "geomean_hin": float(np.exp(np.mean(np.log(r)))), "min": min(r), "max": max(r)}
    for pair in (("c1", "b"), ("c2", "c1"), ("c3", "c2"), ("c2", "b"), ("c3", "b"), ("f1", "b"), ("f2", "f1"), ("f2", "b"), ("c1regrid", "b")):
        if pair[0] in arms and pair[1] in arms:
            ks = [k for k in keys if k in arms[pair[0]] and k in arms[pair[1]]]
            r = [arms[pair[0]][k]["hin"] / arms[pair[1]][k]["hin"] for k in ks]
            g, lo, hi = boot(r)
            R["summary"][f"{pair[0]}/{pair[1]} hin"] = {"tensors": len(ks), "geomean": g, "ci90": [lo, hi], "n_below_1": int(sum(x < 1 for x in r))}
    # table movement: tabs/<short key>.t<r>.npz = refit made from the encode of round r-1 (t1: from b, t2: from c1, ..)
    for k in keys:
        mv = {}
        for r in (1, 2, 3):
            p = f"{root}/{S}/tabs/{short(k)}.t{r}.npz"
            if os.path.exists(p):
                z = np.load(p); mv[f"t{r}"] = json.loads(str(z["info"]))
                # in-sample weighted SSE of the encode's targets x against a table at the SAME assignments: sum_w w (x - v_e)^2 = x2w - 2 sum v xw + sum v^2 wsum
                v_old, v_q = tab365.values(z["q8_in"], z["step_in"]), tab365.values(z["q8"], z["step"])
                wsum, xw, x2w = z["wsum"], z["xw"], float(z["x2w"])
                v_f = np.where(wsum > 0, xw / np.maximum(wsum, 1e-300), v_old)
                sse = lambda v: x2w - 2 * float((v * xw).sum()) + float((v * v * wsum).sum())
                mv[f"t{r}"]["fixed_assignment_sse_gain_pct"] = {"float_refit": 100 * (1 - sse(v_f) / sse(v_old)), "int8_refit": 100 * (1 - sse(v_q) / sse(v_old))}
        if mv: R["tables"][short(k)] = mv
    ref361 = os.environ.get("REF361")           # w361's n = 1 (9 threads) controls: the same recipe, other thread count -> reduction-order noise
    if ref361 and S in ("k250s0", "k250s1"):
        w = load_arm(f"{ref361}/n1" if S == "k250s0" else f"{ref361}/n1s1")
        ks = [k for k in keys if k in w]
        if ks:
            r = [arms["a"][k]["hin"] / w[k]["hin"] for k in ks]; g, lo, hi = boot(r)
            R["a_vs_w361_n1"] = {"tensors": len(ks), "geomean": g, "ci90": [lo, hi], "abs_log_mean": float(np.mean(np.abs(np.log(r)))), "ratios": dict(zip(map(short, ks), r))}
            print("own a (4 threads) / w361 n1 (9 threads), hin:", json.dumps({k: v for k, v in R["a_vs_w361_n1"].items() if k != "ratios"}))
    res[S] = R
    print(f"\n=== set {S}: arms {list(arms)}; ratios H_in-weighted decoded-weight error arm / a (mad)")
    hdr = ["a (mad)"] + [f"{a}/a" for a in arms if a != "a"]
    print(f"{'tensor':36s} {'K':>5s} " + " ".join(f"{h:>9s}" for h in hdr) + "  |  h2s ratios")
    for k in keys:
        v = R["tensors"][short(k)]
        print(f"{short(k):36s} {v['K']:5.3f} {v['a']['hin']:9.3e} " + " ".join(f"{arms[a][k]['hin'] / v['a']['hin']:9.4f}" if k in arms[a] else f"{'-':>9s}" for a in arms if a != "a")
              + "  |  " + " ".join(f"{arms[a][k]['h2s'] / v['a']['h2s']:.4f}" if k in arms[a] else "-" for a in arms if a != "a"))
    for k, v in R["summary"].items(): print(k, json.dumps(v))
    for k, v in R["family"].items(): print("family", k, json.dumps(v))
    for k, v in R["tables"].items():
        print("table", k, " ".join(f"{t}: rms {x['int8_change']['rms_entries']:.4f} (usage-w {x['int8_change'].get('rms_usage_weighted', 0):.4f}) float rms {x['float_refit_change']['rms_entries']:.4f}; in-sample SSE gain float {x['fixed_assignment_sse_gain_pct']['float_refit']:.4f} % int8 {x['fixed_assignment_sse_gain_pct']['int8_refit']:.4f} %; unused {x['unused_entries']} D[{x['D_min']:.3g},{x['D_max']:.3g}]" for t, x in v.items()))
json.dump(res, open(outp, "w"), indent=1)
