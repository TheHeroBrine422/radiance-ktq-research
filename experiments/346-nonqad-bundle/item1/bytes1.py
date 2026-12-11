#!/usr/bin/env python3
"""bytes1.py -- w346 item 1: GDN recurrent-state bytes vs KV bytes for Qwen3.8-27B (config.json) and what radiance 2.7.0 + keptn r0.6.3 actually reserves
(the dad1 serve log of w332: 4 state slots for 2 sequences with speculation = 2 slots a sequence: state_form anchor; 6 host checkpoint slots of 153.38 MiB)."""
import json
c = json.load(open("/workspace/models/qwen38-27b-bf16/config.json")); t = c.get("text_config", c)
L = t["num_hidden_layers"]; types = t["layer_types"]; nG = types.count("linear_attention"); nA = types.count("full_attention")
hk, hv, dk, dv = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
kconv = t["linear_conv_kernel_dim"]; conv_ch = 2 * hk * dk + hv * dv
state_el = hv * dk * dv                       # one layer, one sequence
state_f32 = state_el * 4 * nG                  # bytes, all GDN layers
conv_b = conv_ch * (kconv - 1) * 2 * nG        # bf16 conv window, no speculation
conv_spec = conv_ch * (kconv - 1 + 7) * 2 * nG   # radiance declares conv_width - 1 + n_spec columns (log: 9.38 MiB a slot at depth 7)
kv_tok = nA * t["num_key_value_heads"] * t["head_dim"] * 2 * 2      # bf16 K+V
MiB = 2**20; GiB = 2**30
out = {"layers": L, "gdn_layers": nG, "attn_layers": nA, "state_elems_per_layer": state_el, "state_f32_MiB_per_seq": state_f32 / MiB, "state_f16_MiB_per_seq": state_f32 / 2 / MiB,
       "conv_MiB_per_seq_1slot": conv_b / MiB, "conv_MiB_per_seq_spec7": conv_spec / MiB, "kv_bf16_KiB_per_token": kv_tok / 1024}
# radiance's pool as logged (dad1, spec on): state slots 2 / seq (anchor), conv slots 1 / seq at max-num-seqs 2 (log: 2 slots = 18.75 MiB -> 1 per seq)
rows = []
for seqs in (1, 4, 8):
    for form, slots in (("no-spec (1 slot)", 1), ("spec anchor (2 slots)", 2), ("spec per_candidate (1+7)", 8)):
        s32 = seqs * slots * state_f32 / GiB; s16 = s32 / 2; cv = seqs * (conv_b if slots == 1 else conv_spec) / GiB
        rows.append({"seqs": seqs, "form": form, "state_f32_GiB": round(s32, 3), "state_f16_GiB": round(s16, 3), "saved_GiB": round(s32 - s16, 3), "conv_GiB": round(cv, 4)})
out["rows"] = rows
kvrows = []
for ctx in (8192, 32768, 131072, 204800):
    kvrows.append({"ctx": ctx, "kv_bf16_GiB_per_seq": round(ctx * kv_tok / GiB, 3), "kv_i8_GiB": round(ctx * kv_tok / 2 / GiB, 3), "state_over_kv_c1_f32_anchor": round(2 * state_f32 / (ctx * kv_tok), 3)})
out["kv"] = kvrows
# host checkpoints: one per checkpoint-interval (2048) tokens, pinned host memory, 153.38 MiB each (state + conv) at f32
ck = (state_f32 + conv_spec) / MiB
out["checkpoint_MiB_each_f32"] = ck; out["checkpoint_MiB_each_f16"] = (state_f32 / 2 + conv_spec) / MiB
out["checkpoints_per_128k_session"] = 131072 // 2048
out["checkpoint_GiB_128k_f32"] = ck * 64 / 1024
# product conversion: -1 % KL ~ 22 MB at 2.5 (product.md section 0): VRAM freed by f16 state at c8 speculative in KL-equivalents
for nm, seqs, slots in (("c1 spec", 1, 2), ("c4 spec", 4, 2), ("c8 spec", 8, 2), ("c8 no-spec", 8, 1)):
    saved = seqs * slots * state_f32 / 2
    out["kl_equiv_pct_" + nm.replace(" ", "_")] = round(saved / 22e6, 1)
json.dump(out, open("/workspace/forks/radiance-ktq-research-w346/data/w346/item1/bytes1.json", "w"), indent=1)
print(json.dumps(out, indent=1))
