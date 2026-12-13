#!/usr/bin/env python3
"""mkjobs369.py MAP214.json OUT.txt [ARMS] -- one line per (arm, tensor): "arm key", the 19 w361 / w365 tensors (L8 / L35 / L58, all ten families),
biggest tensors first so the lanes finish together. Arms: t6 t6.5 t7 t7.5 t8 (mad trellis at that K) and i8 / i8col / i8g128 / i8tmse / i8ob128 (run369 int8 modes, K8)."""
import json, sys
m = json.load(open(sys.argv[1]))["weights"]
ARMS = (sys.argv[3] if len(sys.argv) > 3 else "i8,i8col,i8g128,t8,t7,t7.5,t6.5,t6").split(",")
W361 = ("35.self_attn.k_proj 35.self_attn.v_proj 35.self_attn.o_proj 58.linear_attn.in_proj_z 58.linear_attn.out_proj 8.linear_attn.in_proj_z 8.linear_attn.out_proj "
        "58.linear_attn.in_proj_qkv 8.linear_attn.in_proj_qkv 35.self_attn.q_proj 35.mlp.down_proj 35.mlp.gate_proj 35.mlp.up_proj 58.mlp.down_proj 58.mlp.gate_proj "
        "58.mlp.up_proj 8.mlp.down_proj 8.mlp.gate_proj 8.mlp.up_proj").split()
P = "model.language_model.layers."
size = {k: v["rows"] // (2 if v["stacked"] else 1) * v["cols"] for v in m.values() for k in v["keys"]}
keys = sorted((P + s for s in W361), key=lambda k: -size[k])
with open(sys.argv[2], "w") as f:
    for arm in ARMS:
        for k in keys: f.write(f"{arm} {k}\n")
print(len(keys), "tensors,", sum(size[k] for k in keys) / 1e6, "M weights per arm,", len(ARMS), "arms")
