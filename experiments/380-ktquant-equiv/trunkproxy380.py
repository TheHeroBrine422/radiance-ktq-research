#!/usr/bin/env python3
"""trunkproxy380.py OUT.json -- trunk-wide per-tensor proxy_hin of the two encodes of the shipped 2.50 allocation at seed offset 1 with the same sign draws: our QC (w367, `rxq quant`, log.jsonl
proxy_err) and ktquant (tool.jsonl proxy_after_refit); both are tr(E H E^T)/tr(W H W^T) with the undamped calib H (validated equal to bench380's decode-based proxy_hin to 4 digits).
Geometric mean ratio ours / ktquant per family, all 400 tensors; plus Sigma encode wall of both."""
import json, math, os, collections, sys
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
from rxq import qwen35
qc = {}
for l in open("/data/q27/w367/arms/QC/q/log.jsonl"):
    r = json.loads(l); qc[r["key"]] = r
kd = "/data/q27/w380/trunk/ktq"; rows = []; wall_q = wall_k = 0.0
for key in qwen35.trunk_keys(64):
    kj = [json.loads(l) for l in open(f"{kd}/{key}/tool.jsonl")]
    t = next(j for j in kj if "proxy_after_refit" in j); s = next(j["sec"] for j in kj if "sec" in j)
    r = qc[key]; st = r["rxq"]["stages"] or {}
    rows.append({"key": key, "fam": qwen35.family(key), "K": r["K"], "ours": r["proxy_err"], "ktq": t["proxy_after_refit"], "ratio": r["proxy_err"] / t["proxy_after_refit"]})
    wall_q += r["rxq"]["wall"] - st.get("save_wq", 0.0); wall_k += s["quantize"] + s["load"]
agg = collections.defaultdict(list)
for x in rows: agg[x["fam"]].append(x["ratio"]); agg["ALL"].append(x["ratio"])
rd = [x["ratio"] for x in rows if x["fam"] in qwen35.READERS]; wr = [x["ratio"] for x in rows if x["fam"] in qwen35.WRITERS]
g = lambda v: math.exp(sum(map(math.log, v)) / len(v))
out = {"per_family_geo_ratio_ours_over_ktq": {f: round(g(v), 4) for f, v in agg.items()}, "readers_geo": round(g(rd), 4), "writers_geo": round(g(wr), 4), "n": len(rows),
       "ours_sum_wall_h_profiled_no_save_wq": round(wall_q / 3600, 3), "ktq_sum_quantize_plus_load_h": round(wall_k / 3600, 3), "tensors": rows}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: v for k, v in out.items() if k != "tensors"})
for f, v in agg.items(): print(f"{f:12s} n={len(v):3d} geo {g(v):.4f} min {min(v):.4f} max {max(v):.4f}")
