# What could a loop still gain over DW on the 27B? (exploratory, after the marks; text only)

## Known maps, predicted from the prices (additive), text of w480's slice dj (300 documents, one encode)

| change | from uniform's prices | from DW's prices | real KL, typical % [95 %] | pooled % |
|---|---|---|---|---|
| DW / U | -15.52 | -15.55 | -12.3 [-13.5, -11.0] | -12.4 |
| S / U | -18.00 | -18.09 | -13.0 [-14.4, -11.5] | -13.5 |
| S / DW | -2.94 | -3.01 | -0.5 [-1.8, +1.0] | -1.3 |
| V1 / DW | -3.60 | -4.48 | not read | |

(documents: 300)

## Simulated loop from DW

| after round | weights off DW, % | promised, in sample % | cross-fitted % [sd over splits] | the same, typical document |
|---|---|---|---|---|
| 1 | 2 | -1.23 | -0.90 [0.28] | -0.71 |
| 2 | 3 | -1.75 | -1.18 [0.38] | -0.89 |
| 3 | 3 | -1.75 | -1.19 [0.39] | -0.89 |

Round 3's map, documents redrawn (moves fixed, in sample): [-2.08, -1.47] %

## The same loop with a looser gate, and priced by the uniform pass (65 other documents, other codes)

| noise gate | weights off DW, % (rounds 1 / 2 / 3) | in sample, round 3 % | cross-fitted, round 3 % [sd] | **by the uniform pass, rounds 1 / 2 / 3 %** |
|---|---|---|---|---|
| 52 documents (what step A has) | 2 / 3 / 3 | -1.74 | -1.20 [0.33] | **-1.08 / -1.49 / -1.49** |
| as with 223 documents (step B's plan) | 10 / 12 / 12 | -3.98 | -2.63 [0.33] | **-2.13 / -2.89 / -2.96** |
| none | 25 / 42 / 51 | -8.32 | -5.14 [0.95] | **-3.78 / -5.83 / -6.52** |

Best map on the whole menu by these prices, no step limit: -8.61 % in sample, -5.20 % cross-fitted [0.98]; 51 % of the weights off DW; the same map by the uniform pass: -6.56 %

## Sensitivity: gate + up in layers 48-63 priced at 0.77 (kinds27.py; found on w480's mixes around DW, so not independent)

| map against DW | prices as they are: DW pass / uniform pass % | with the correction: DW pass / uniform pass % |
|---|---|---|
| S (real -0.5 [-1.8, +1.0]) | -3.01 / -2.94 | -2.99 / -2.93 |
| V1, real eighths | -4.48 / -3.60 | -4.25 / -3.35 |
| loop, 3 rounds, gate as with 223 documents | -3.88 / -2.87 | -3.91 / -2.84 |
| the same loop on corrected prices | -3.86 / -2.74 | -3.99 / -2.83 |

Loop with 223 documents, moves in bits a weight, layers 0-15 / 16-31 / 32-47 / 48-63: attn_k -0.75 / -0.12 / +0.25 / +0.50; attn_output -0.19 / -0.31 / +0.00 / +0.00; attn_qg -0.31 / -0.38 / -0.12 / +0.06; attn_v -0.19 / -0.06 / +0.38 / +0.44; ffn_down +0.02 / +0.00 / +0.00 / +0.00; ffn_gate_up +0.00 / +0.00 / +0.02 / +0.02; ssm_out +0.33 / -0.06 / +0.02 / +0.00; ssm_qkv +0.10 / -0.08 / +0.06 / +0.00; ssm_z -0.06 / +0.02 / -0.04 / +0.00

## Damage by kind and depth quarter, % of the total, brought to K 2.5: prices at uniform / at DW / DW's fit; and the first round's move (bits a weight)

| kind | layers 0-15 | 16-31 | 32-47 | 48-63 | round 1-3 moves |
|---|---|---|---|---|---|
| attn_k | 0.1 / -0.0 / 0.1 | 0.1 / 0.1 / 0.1 | 0.3 / 0.3 / 0.1 | 0.4 / 0.4 / 0.1 | -0.38 / -0.12 / +0.00 / +0.31 |
| attn_output | 0.2 / 0.5 / 0.9 | 0.6 / 0.4 / 0.9 | 0.8 / 0.8 / 0.9 | 1.0 / 1.0 / 0.9 | +0.00 / +0.00 / +0.00 / +0.00 |
| attn_qg | 0.1 / 0.1 / 0.8 | 0.3 / 0.3 / 0.8 | 0.6 / 0.5 / 0.8 | 0.8 / 0.8 / 0.8 | -0.25 / -0.12 / +0.00 / +0.00 |
| attn_v | 0.0 / 0.2 / 0.3 | 0.5 / 0.3 / 0.3 | 0.6 / 0.6 / 0.3 | 0.8 / 0.7 / 0.3 | -0.06 / +0.00 / +0.19 / +0.31 |
| ffn_down | 3.7 / 3.3 / 4.1 | 4.6 / 4.2 / 5.0 | 5.7 / 5.6 / 4.7 | 16.6 / 15.9 / 14.8 | +0.00 / +0.00 / +0.00 / +0.00 |
| ffn_gate_up | 4.2 / 4.0 / 5.0 | 6.6 / 6.7 / 6.6 | 8.7 / 8.4 / 8.5 | 22.1 / 23.1 / 20.0 | +0.00 / +0.00 / +0.00 / +0.00 |
| ssm_out | 1.6 / 1.8 / 0.9 | 1.7 / 1.7 / 2.7 | 2.0 / 1.9 / 1.8 | 3.5 / 3.5 / 3.6 | +0.12 / +0.00 / +0.00 / +0.00 |
| ssm_qkv | 1.8 / 2.0 / 1.5 | 1.2 / 1.4 / 2.0 | 1.7 / 1.8 / 1.7 | 2.2 / 2.9 / 2.9 | +0.04 / +0.00 / +0.00 / +0.00 |
| ssm_z | 1.8 / 1.5 / 1.7 | 0.7 / 1.0 / 0.9 | 0.9 / 0.9 / 1.5 | 1.6 / 1.6 / 1.8 | +0.02 / +0.02 / +0.00 / +0.00 |
