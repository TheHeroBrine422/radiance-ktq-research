
## Mix L0

| | text (148) | own-tools (92) | own-agent (25) | score 60 / 15 / 25 |
|---|---|---|---|---|
| **typical document**, real KL against D1, % (the loop's own documents) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.00 |
| pooled, % | +0.0 | +0.0 | +0.0 | +0.00 |
| half the dial's sum / KL | 1.02 | 1.00 | 0.92 | |

Marginals (damage per weight, log2): spread 0.52; by depth quarter -0.03 / +0.35 / -0.03 / -0.29. Units that may go up 26, down 23 (clear of the document noise).

Moves to L1: 11 % of the weights up, 11 % down; promised score -3.23 %. Mean K by depth quarter 2.83 / 2.29 / 2.43 / 2.44; by family attn_k 2.92, attn_output 2.79, attn_qg 2.12, attn_v 3.25, ffn_down 2.59, ffn_gate_up 2.47, ssm_out 3.01, ssm_qkv 2.29, ssm_z 2.54.

## Mix L1

| | text (148) | own-tools (92) | own-agent (25) | score 60 / 15 / 25 |
|---|---|---|---|---|
| **typical document**, real KL against D1, % (the loop's own documents) | -1.4 [-2.1, -0.6] | -3.8 [-6.6, -1.2] | +1.0 [-8.2, +10.6] | -1.15 |
| pooled, % | -1.3 | -2.5 | +0.8 | -0.99 |
| half the dial's sum / KL | 1.01 | 1.00 | 0.94 | |

Promised for this step, pooled: score -3.23 %; measured -0.99 %.

Marginals (damage per weight, log2): spread 0.38; by depth quarter -0.01 / +0.22 / -0.04 / -0.17. Units that may go up 19, down 14 (clear of the document noise).

Moves to L2: 11 % of the weights up, 11 % down; promised score -1.60 %. Mean K by depth quarter 2.81 / 2.37 / 2.38 / 2.43; by family attn_k 2.92, attn_output 2.88, attn_qg 2.12, attn_v 3.25, ffn_down 2.62, ffn_gate_up 2.46, ssm_out 3.06, ssm_qkv 2.28, ssm_z 2.47.

## Mix L2

| | text (148) | own-tools (92) | own-agent (25) | score 60 / 15 / 25 |
|---|---|---|---|---|
| **typical document**, real KL against D1, % (the loop's own documents) | -2.4 [-3.5, -1.2] | -4.3 [-8.5, -0.3] | +0.8 [-6.6, +11.6] | -1.90 |
| pooled, % | -1.5 | -5.0 | -1.9 | -2.14 |
| half the dial's sum / KL | 1.02 | 0.99 | 0.95 | |

Promised for this step, pooled: score -1.60 %; measured -1.16 %.

Marginals (damage per weight, log2): spread 0.29; by depth quarter +0.10 / +0.01 / +0.04 / -0.16. Units that may go up 8, down 4 (clear of the document noise).

Moves to L3: 3 % of the weights up, 3 % down; promised score -0.44 %. Mean K by depth quarter 2.82 / 2.35 / 2.38 / 2.44; by family attn_k 2.88, attn_output 2.88, attn_qg 2.21, attn_v 3.29, ffn_down 2.62, ffn_gate_up 2.46, ssm_out 3.06, ssm_qkv 2.26, ssm_z 2.46.

## Mix L3

| | text (148) | own-tools (92) | own-agent (25) | score 60 / 15 / 25 |
|---|---|---|---|---|
| **typical document**, real KL against D1, % (the loop's own documents) | -2.4 [-3.5, -1.1] | -5.8 [-10.6, -1.8] | -2.1 [-14.2, +11.0] | -2.82 |
| pooled, % | -1.5 | -4.9 | -6.4 | -3.26 |
| half the dial's sum / KL | 0.00 | 0.00 | 0.00 | |

Promised for this step, pooled: score -0.44 %; measured -1.15 %.

**The loop ends: three rounds done. Result: L3.**
