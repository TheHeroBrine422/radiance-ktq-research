| dial | documents | scored rows | KL a row | half the sum / KL [95 %, documents] | layers 0-5 | 6-11 | 12-17 | 18-23 [95 %] | rank corr. with `price`, 24 bands | 126 units | odd / even documents, 24 bands |
|---|---|---|---|---|---|---|---|---|---|---|---|
| text | 148 | 149874 | 0.1237 | 1.05 [1.00, 1.09] | 45.1 | 16.4 | 17.7 | 20.9 [19.2, 22.7] | 0.94 | 0.84 | 0.98 |
| tools | 86 | 13353 | 0.0637 | 0.83 [0.76, 0.89] | 29.9 | 24.5 | 30.0 | 15.6 [14.5, 16.8] | 0.22 | 0.11 | 0.97 |
| agentic | 8 | 5245 | 0.1733 | 0.91 [0.82, 1.02] | 41.4 | 27.3 | 21.2 | 10.1 [7.4, 12.7] | 0.64 | 0.44 | 0.86 |
| `price`'s 90 reads (M) | | | | | 42.3 | 16.5 | 18.9 | 22.3 | - | - | |
| `price`'s 30 other reads (MC) | | | | | 35.5 | 19.7 | 21.4 | 23.4 | 0.71 | 0.71 | |

Text dial against MC's reads, 24 bands: 0.79.  Units with a negative sum: text 0, tools 33, agentic 17.  Text against tools: 0.36 over bands; text against agentic 0.75.
Second-order price (sampled labels, each unit alone, text; descriptive): sum / KL 0.89, quarters 44.8 / 15.6 / 17.5 / 22.2, rank correlation with `price` 0.87 over bands, 0.78 over units.

**Marks (text dial):** 1 sum rule pass; 2 depth pass; 3 rank correlation pass; 4 split halves pass -> **PASS**

| mean K | layers 0-5 | layers 6-11 | layers 12-17 | layers 18-23 | attn_k | attn_output | attn_qg | attn_v | ffn_down | ffn_gate_up | ssm_out | ssm_qkv | ssm_z | units at 1.5 / 4 | weights off 2.5 | promised KL against uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DM-2.5 | 2.86 | 2.40 | 2.43 | 2.31 | 2.83 | 2.83 | 2.25 | 3.50 | 2.62 | 2.54 | 2.92 | 2.17 | 2.19 | 12 / 5 | 40 % | -14.6 % |
| DT-2.5 | 2.94 | 2.33 | 2.28 | 2.44 | 3.00 | 3.00 | 2.08 | 3.67 | 2.67 | 2.44 | 3.14 | 2.25 | 2.42 | 1 / 5 | 56 % | -15.0 % |
