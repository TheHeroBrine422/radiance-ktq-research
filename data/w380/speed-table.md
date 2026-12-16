| family | K | ours wall s (warm: not the first tensor of its process) | ktquant quantize s | ktquant quantize+load s | ours / ktq quantize | ours / ktq (+load) |
|---|---|---|---|---|---|---|
| attn_qg | 2.5 | 25.60 | 14.54 | 14.76 | 1.76 | 1.73 |
| attn_qg | 4 | 17.49 | 13.89 | 14.11 | 1.26 | 1.24 |
| attn_k | 2.5 | 1.15 | 0.56 | 0.68 | 2.05 | 1.69 |
| attn_k | 4 | 0.91 | 0.54 | 0.66 | 1.70 | 1.38 |
| ssm_qkv | 2.5 | 6.07 | 3.51 | 3.70 | 1.73 | 1.64 |
| ssm_qkv | 4 | 4.30 | 3.36 | 3.55 | 1.28 | 1.21 |
| ssm_z | 2.5 | 3.79 | 2.16 | 2.31 | 1.76 | 1.64 |
| ssm_z | 4 | 2.73 | 2.06 | 2.21 | 1.32 | 1.23 |
| attn_output | 2.5 | 5.06 | 2.27 | 2.48 | 2.23 | 2.04 |
| attn_output | 4 | 3.97 | 2.17 | 2.38 | 1.83 | 1.67 |
| ssm_out | 2.5 | 5.07 | 2.26 | 2.47 | 2.24 | 2.05 |
| ssm_out | 4 | 4.01 | 2.16 | 2.36 | 1.86 | 1.70 |
| ffn_gate | 2.5 | 9.90 | 5.95 | 6.20 | 1.66 | 1.60 |
| ffn_gate | 4 | 6.94 | 5.71 | 5.95 | 1.22 | 1.17 |
| ffn_down | 2.5 | 17.04 | 9.03 | 10.34 | 1.89 | 1.65 |
| ffn_down | 4 | 13.56 | 8.72 | 10.03 | 1.56 | 1.35 |
geo mean K2.5: ours / ktq quantize 1.90, with load 1.75
geo mean K4: ours / ktq quantize 1.48, with load 1.36
 00:19:46 up 7 days, 15:46,  6 users,  load average: 36.56, 19.52, 14.40
 00:32:33 up 7 days, 15:59,  7 users,  load average: 5.69, 8.02, 11.11

