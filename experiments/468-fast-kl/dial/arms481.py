#!/usr/bin/env python3
"""arms481.py MAPS_480.json DIAL_MAPS.json PRICE.json OUT_BASE.json OUT_SWAP.json (no card): arms of the hermes question.
-a = the codes that were judged (seed 0).  -b = a second draw of the same map: every unit takes w480's seed-1 codes where one of its three seed-1 levels (U, M2, C2) holds that unit at that K, else seed 0.  Swap arms: one family of a dial map put back to K 2.5."""
import json, sys
M = json.load(open(sys.argv[1]))["maps"]; M.update(json.load(open(sys.argv[2]))["maps"]); un = json.load(open(sys.argv[3]))["units"]; W = "/hero/q27/w480/levels"; s1 = {"U-2.5-s1": M["U-2.5"], "M2-2.5-s1": M["M2-2.5"], "C2-2.5-s1": M["C2-2.5"]}; T = sum(u["numel"] for u in un)
def arm(name, m, b):
    src, c = {}, 0
    for u in un:
        k = m[u["name"]]; l = next((l for l, q in s1.items() if q[u["name"]] == k), None) if b else None; c += u["numel"] * bool(l); src.update({x: f"{W}/{l}" if l else f"{W}/K{k:g}" for x in u["keys"]})
    if b: print(name, f"seed-1 codes for {100 * c / T:.0f} % of the weights")
    return {"name": name, "src": src}
G = {"attention": ("attn_k", "attn_output", "attn_qg", "attn_v"), "down": ("ffn_down",), "gate-up": ("ffn_gate_up",), "gdn-out": ("ssm_out",), "gdn-in": ("ssm_qkv", "ssm_z")}
base = [arm(f"{a}-{d}", M[f"{a}-2.5"], d == "b") for a in ("U", "DM", "DT", "M2", "C2") for d in "ab"]
swap = [arm(f"{a}-{d}.{g}", {u["name"]: 2.5 if u["role"] in r else M[f"{a}-2.5"][u["name"]] for u in un}, d == "b") for a in ("DM", "DT") for d in "ab" for g, r in G.items()]
json.dump(base, open(sys.argv[4], "w")); json.dump(swap, open(sys.argv[5], "w")); print(len(base), len(swap))
