#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fam316.py (w316) -- the arms: one tensor per family x two depths of Qwen3.8-27B, the keys of each, the shipped-2.50 K of each
(map214.json rate of its container weight), the Adam-free regex, the post passes the shipped file applies after the job (writers: C9 fold into svh; gate / up: swj).
Importable (ARMS, arm(tag)) and a CLI: `fam316.py list` prints the table, `fam316.py TAG` prints one arm as JSON."""
import json, sys

L = "model.language_model.layers"
# family -> (key suffixes, map container name, post pass)
FAMILIES = {
    "q": (["self_attn.q_proj"], "attn_qg", None), "k": (["self_attn.k_proj"], "attn_k", None), "v": (["self_attn.v_proj"], "attn_v", None),
    "o": (["self_attn.o_proj"], "attn_output", "c9"),
    "qkv": (["linear_attn.in_proj_qkv"], "ssm_qkv", None), "out": (["linear_attn.out_proj"], "ssm_out", "c9"),
    "gate": (["mlp.gate_proj"], "ffn_gate_up", "swj"), "up": (["mlp.up_proj"], "ffn_gate_up", "swj"), "down": (["mlp.down_proj"], "ffn_down", None),
}
PARTNER = {"gate": "mlp.up_proj", "up": "mlp.gate_proj"}      # the swj pair: re-encoded plain from the original weight for the swj source, refitted (its scale only) with the arm's
# (family, layer): full attention at l % 4 == 3 -> L11 (early-mid; L12 is GDN) and L43 (late; L44 is GDN)
PLAN = [("gate", 12), ("gate", 44), ("up", 12), ("up", 44), ("down", 12), ("o", 43), ("out", 44), ("qkv", 12), ("q", 11), ("v", 43), ("k", 43), ("o", 11), ("out", 12), ("qkv", 44), ("q", 43),
        ("v", 11), ("k", 11), ("down", 44)]      # queue order: the four gate / up arms first (they share one swj pass and the riskiest new path), then one arm per family, down44 last (reused)
# gate and up are two families (a joint gate + up arm, 178 M freed weights, ran out of the 32 GB card at the recipe's memory: peak 30.9 GiB + OOM at step 6)
EXISTING = {"down44": "/data/q27/w306/runs/lr1e-4"}      # w306's 2.0 M-row lr 1e-4 arm (no --clip-doc), its re-encoded level is reused


def arm(tag, map_path="/data/q27/w214/lv/2.50/map214.json"):
    fam = tag.rstrip("0123456789"); layer = int(tag[len(fam):])
    sufs, cont, post = FAMILIES[fam]
    keys = [f"{L}.{layer}.{s}" for s in sufs]
    K = None
    try: K = json.load(open(map_path))["weights"][f"blk.{layer}.{cont}.weight"]["rate"]
    except FileNotFoundError: pass
    partner = [f"{L}.{layer}.{PARTNER[fam]}"] if fam in PARTNER else []
    return {"tag": tag, "family": fam, "layer": layer, "keys": keys, "partner": partner, "container": f"blk.{layer}.{cont}.weight", "K": K, "post": post,
            "train_regex": r"layers\.%d\.(%s):m$" % (layer, "|".join(s.replace(".", r"\.") for s in sufs))}


ARMS = [f"{f}{l}" for f, l in PLAN]

if __name__ == "__main__":
    if sys.argv[1] == "list":
        for t in ARMS: a = arm(t); print(t, a["keys"], a["K"], a["post"], "existing" if t in EXISTING else "")
    else: print(json.dumps(arm(sys.argv[1])))
