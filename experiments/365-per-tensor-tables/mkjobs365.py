#!/usr/bin/env python3
"""mkjobs365.py MAP250 MAP400 OUT.txt -- the job queue: "set key K seed passes band", biggest tensors first inside each stage.
set k250s0: the 19 w361 tensors at the shipped 2.50 pick's K (map214 of 2.50), passes a,b,c1,c2   (c3 queued last, own lines)
set k400s0: the 10 smaller of them at the 4.00 pick's K (map214 of 4.00)                         passes a,b,c1,c2
set k250s1: 4 tensors, second draw (seed offset 1), 2.50 K                                       passes a,b,c1,c2"""
import json, sys
m250, m400 = [json.load(open(p))["weights"] for p in sys.argv[1:3]]
W361 = ("35.self_attn.k_proj 35.self_attn.v_proj 35.self_attn.o_proj 58.linear_attn.in_proj_z 58.linear_attn.out_proj 8.linear_attn.in_proj_z 8.linear_attn.out_proj "
        "58.linear_attn.in_proj_qkv 8.linear_attn.in_proj_qkv 35.self_attn.q_proj 35.mlp.down_proj 35.mlp.gate_proj 35.mlp.up_proj 58.mlp.down_proj 58.mlp.gate_proj "
        "58.mlp.up_proj 8.mlp.down_proj 8.mlp.gate_proj 8.mlp.up_proj").split()
P = "model.language_model.layers."
def table(m):
    t = {}
    for v in m.values():
        for k in v["keys"]: t[k] = (v["rate"], v["rows"] // (2 if v["stacked"] else 1) * v["cols"])
    return t
t250, t400 = table(m250), table(m400)
BANDS = (2.0, 2.5, 3.0, 4.0)
band = lambda K: min(BANDS, key=lambda b: (abs(b - K), b))
SMALL400 = [s for s in W361 if t400[P + s][1] <= 63e6]
SEED1 = "35.self_attn.k_proj 35.self_attn.v_proj 35.self_attn.o_proj 58.linear_attn.in_proj_z".split()
rows = []
def add(set_, names, t, so, passes):
    for s in sorted(names, key=lambda s: -t[P + s][1]):
        K = t[P + s][0]; rows.append(f"{set_} {P + s} {K} {so} {passes} {band(K):g}")
add("k250s0", W361, t250, 0, "a,b,c1,c2")
add("k400s0", SMALL400, t400, 0, "a,b,c1,c2")
add("k250s1", SEED1, t250, 1, "a,b,c1,c2")
add("k250s0", W361, t250, 0, "c3")
open(sys.argv[3], "w").write("\n".join(rows) + "\n")
print(len(rows), "jobs;", len(SMALL400), "tensors at 4.00 K:", SMALL400)
