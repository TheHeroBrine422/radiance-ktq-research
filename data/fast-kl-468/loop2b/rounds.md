
## Mix L0

| | text | hermes | glaive | own | agentic | score 60 / 10 / 10 / 10 / 10 |
|---|---|---|---|---|---|---|
| real KL against uniform, % (the loop's own documents) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.0 |
| half the dial's sum / KL | 1.05 | 0.95 | 0.83 | 0.95 | 0.91 | |

Marginals (damage per weight, log2): spread 0.84; by depth quarter +0.74 / -0.15 / -0.15 / -0.45. Units that may go up 34, down 23 (clear of the document noise).

Moves to L1: 12 % of the weights up, 12 % down, half a bit each. Mean K by depth quarter 2.69 / 2.46 / 2.45 / 2.39; by family attn_k 2.67, attn_output 2.83, attn_qg 2.25, attn_v 3.00, ffn_down 2.60, ffn_gate_up 2.52, ssm_out 2.72, ssm_qkv 2.31, ssm_z 2.28.

## Mix L1

| | text | hermes | glaive | own | agentic | score 60 / 10 / 10 / 10 / 10 |
|---|---|---|---|---|---|---|
| real KL against uniform, % (the loop's own documents) | -11.4 [-13.0, -9.8] | +5.2 [+1.9, +9.0] | -33.3 [-37.5, -29.1] | -3.0 [-6.0, -0.7] | -8.2 [-11.4, -4.5] | -10.8 |
| half the dial's sum / KL | 1.02 | 0.96 | 1.10 | 0.95 | 0.88 | |

Promised for this step: score -9.3 %; measured -10.8 %.

Marginals (damage per weight, log2): spread 0.45; by depth quarter +0.27 / -0.12 / -0.04 / -0.11. Units that may go up 21, down 2 (clear of the document noise).

Moves to L2: 2 % of the weights up, 2 % down, half a bit each. Mean K by depth quarter 2.68 / 2.47 / 2.46 / 2.39; by family attn_k 2.75, attn_output 2.83, attn_qg 2.17, attn_v 3.25, ffn_down 2.60, ffn_gate_up 2.50, ssm_out 2.86, ssm_qkv 2.31, ssm_z 2.33.

## Mix L2

| | text | hermes | glaive | own | agentic | score 60 / 10 / 10 / 10 / 10 |
|---|---|---|---|---|---|---|
| real KL against uniform, % (the loop's own documents) | -12.8 [-14.7, -11.0] | -1.0 [-4.0, +1.9] | -28.8 [-34.5, -22.9] | -4.3 [-7.1, -1.7] | -10.4 [-13.3, -6.4] | -12.1 |
| half the dial's sum / KL | 1.02 | 0.97 | 1.16 | 0.96 | 0.88 | |

Promised for this step: score -1.7 %; measured -1.5 %.

Marginals (damage per weight, log2): spread 0.41; by depth quarter +0.29 / -0.14 / -0.06 / -0.10. Units that may go up 13, down 2 (clear of the document noise).

Moves to L3: 2 % of the weights up, 2 % down, half a bit each. Mean K by depth quarter 2.70 / 2.44 / 2.46 / 2.39; by family attn_k 2.92, attn_output 2.83, attn_qg 2.17, attn_v 3.42, ffn_down 2.60, ffn_gate_up 2.48, ssm_out 3.00, ssm_qkv 2.31, ssm_z 2.33.

## Mix L3

| | text | hermes | glaive | own | agentic | score 60 / 10 / 10 / 10 / 10 |
|---|---|---|---|---|---|---|
| real KL against uniform, % (the loop's own documents) | -13.5 [-15.4, -11.7] | +3.0 [-0.3, +6.4] | -36.1 [-42.2, -30.3] | -3.9 [-6.8, -1.1] | -10.0 [-13.3, -6.5] | -12.8 |
| half the dial's sum / KL | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | |

Promised for this step: score -0.7 %; measured -0.8 %.

**The loop ends: three rounds done. Result: L3.**
