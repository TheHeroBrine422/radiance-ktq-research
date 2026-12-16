#!/usr/bin/env python3
"""speedsum380.py SPEEDDIR -- the per-tensor timing table of speed380.sh: ours (rxq quant job wall, profiler off) vs ktquant (tool 'quantize' seconds and quantize + load) per family at K 2.5 / 4, min over the 2 repetitions."""
import json, glob, os, sys, collections
d = sys.argv[1]; fams = ["attn_qg", "attn_k", "ssm_qkv", "ssm_z", "attn_output", "ssm_out", "ffn_gate", "ffn_down"]; rows = []
for f in fams:
    for K in ("2.5", "4"):
        o = []; k = []
        for rep in (1, 2):
            p = f"{d}/ours/{f}.r{rep}.K{K}/log.jsonl"
            if os.path.exists(p): o.append(json.loads(open(p).readline())["rxq"]["wall"])
            p = f"{d}/ktq.{f}.r{rep}.jsonl"
            if os.path.exists(p):
                for l in open(p):
                    j = json.loads(l)
                    if "sec" in j and "%g" % float(j["K"]) == K: k.append((j["sec"]["quantize"], j["sec"]["quantize"] + j["sec"]["load"]))
        if K == "2.5":     # the warm K2.5: the second K of speed380b.sh's `-K 4,2.5` process (the first K of a process pays kernel / BLAS / allocator start-up inside its wall)
            p = f"{d}/oursb/{f}.K2.5/log.jsonl"
            if os.path.exists(p): o = [json.loads(open(p).readline())["rxq"]["wall"]]
        if o and k: rows.append((f, K, min(o), min(x[0] for x in k), min(x[1] for x in k)))
print("| family | K | ours wall s (warm: not the first tensor of its process) | ktquant quantize s | ktquant quantize+load s | ours / ktq quantize | ours / ktq (+load) |\n|---|---|---|---|---|---|---|")
for f, K, o, q, ql in rows: print(f"| {f} | {K} | {o:.2f} | {q:.2f} | {ql:.2f} | {o/q:.2f} | {o/ql:.2f} |")
import math
for K in ("2.5", "4"):
    r = [(o / q, o / ql) for f, k, o, q, ql in rows if k == K]
    print(f"geo mean K{K}: ours / ktq quantize {math.exp(sum(math.log(x[0]) for x in r)/len(r)):.2f}, with load {math.exp(sum(math.log(x[1]) for x in r)/len(r)):.2f}")
print(open(f"{d}/uptime.txt").read())
