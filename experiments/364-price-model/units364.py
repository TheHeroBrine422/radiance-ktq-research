#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""units364.py MAPDIR_FILE PRICES_FILE OUT.json (w364, INDEX #354) -- the 336 trunk units of the shipped V1 2.50 pick (w354's map-2.50.json) with their band / family / depth,
the candidate K of the -1/2 / +1/2 encodes (w354 mkcand354 rule: clip to [1, 7]) and the two gradient-price slopes from w354's 2.50 price pass (prices-2.50.json):
  g2 = [e2(K_p) - e2(K_m)] / (K_p - K_m)   second-order price slope per K (e2 = exp(a + g (K - K_s)), w354's e-curve; negative: more bits, less error energy)
  g1 = [P1_p - P1_m] / (K_p - K_m)         first-order price slope per K (P1 of the candidate moves, KL per scored row)
both divided by KL_REF (the shipped pick's mean KL on F2-CX A, 0.0552), so a perfectly calibrated price has b = 1 in beta_i = b g_i.
Bands (24): gate_up x 4 depth quartiles of the 64 layers, down x 4, GDN in_proj_qkv x 4, GDN in_proj_z x 4, GDN out_proj x 4 (depth quartiles by layer index 0-15 / 16-31 /
32-47 / 48-63), full-attention q, k, v, o x 1 each (16 layers each)."""
import json, math, re, sys

KL_REF = 0.0552
KMIN, KMAX = 1.0, 7.0
FAMS = {"mlp.gate_proj": "gate_up", "mlp.down_proj": "down", "linear_attn.in_proj_qkv": "gdn_qkv", "linear_attn.in_proj_z": "gdn_z", "linear_attn.out_proj": "gdn_out",
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_o"}


def build(map_path, price_path):
    m = json.load(open(map_path))["weights"]; pr = json.load(open(price_path))["units"]
    units = []
    for u, v in m.items():
        key0 = v["keys"][0]; layer = int(re.search(r"layers\.(\d+)\.", key0).group(1))
        fam = next(f for s, f in FAMS.items() if key0.endswith(s))
        band = f"{fam}-d{layer // 16}" if not fam.startswith("attn") else fam
        Ks = v["rate"]; Km = min(KMAX, max(KMIN, Ks - 0.5)); Kp = min(KMAX, max(KMIN, Ks + 0.5))
        c = pr[u]["c"]; ec = pr[u]["ecurve"]
        assert abs(c["m"]["K"] - Km) < 1e-9 and abs(c["p"]["K"] - Kp) < 1e-9
        e2 = lambda K: math.exp(ec["a"] + ec["g"] * (K - Ks))
        units.append({"unit": u, "keys": v["keys"], "layer": layer, "family": fam, "band": band, "K_s": Ks, "K_m": Km, "K_p": Kp, "numel": v["rows"] * v["cols"],
                      "g2": (e2(Kp) - e2(Km)) / (Kp - Km) / KL_REF, "g1": (c["p"]["P1"] - c["m"]["P1"]) / (Kp - Km) / KL_REF,
                      "e_s": pr[u]["e_s"], "P2_m": c["m"]["P2"], "P2_p": c["p"]["P2"], "P1_m": c["m"]["P1"], "P1_p": c["p"]["P1"]})
    return units


if __name__ == "__main__":
    units = build(sys.argv[1], sys.argv[2])
    json.dump({"kl_ref": KL_REF, "units": units}, open(sys.argv[3], "w"), indent=0)
    bands = sorted({u["band"] for u in units}); print(len(units), "units", len(bands), "bands")
    for b in bands:
        us = [u for u in units if u["band"] == b]
        print(f"{b:14s} n={len(us):3d} numel/unit={us[0]['numel']/1e6:7.1f}M  g2 mean {sum(x['g2'] for x in us)/len(us):+.5f}  g1 mean {sum(x['g1'] for x in us)/len(us):+.5f}")
