| tensor | K | encoder | total s | trellis search (LDLQ + scale search) | LDLQ feedback, Hessian factor / prep, tile CD | scale refit | pack, host, other | C9 |
|---|---|---|---|---|---|---|---|---|
| L10gate | 2.5 | ktquant | 5.16 | 4.10 | 0.40 | 0.49 | 0.17 | - |
| L10gate | 2.5 | ours rxq | 8.39 | 6.74 | 0.57 | 0.85 | 0.23 | 0.00 |
| L10gate | 4 | ktquant | 4.78 | 3.70 | 0.41 | 0.49 | 0.19 | - |
| L10gate | 4 | ours rxq | 5.96 | 4.28 | 0.57 | 0.88 | 0.23 | 0.00 |
| L10qkv | 2.5 | ktquant | 2.95 | 2.33 | 0.24 | 0.28 | 0.10 | - |
| L10qkv | 2.5 | ours rxq | 5.18 | 3.96 | 0.42 | 0.63 | 0.17 | 0.00 |
| L10qkv | 4 | ktquant | 2.83 | 2.19 | 0.25 | 0.28 | 0.11 | - |
| L10qkv | 4 | ours rxq | 3.77 | 2.50 | 0.45 | 0.65 | 0.17 | 0.00 |
| L39o | 2.5 | ktquant | 2.07 | 1.42 | 0.21 | 0.37 | 0.07 | - |
| L39o | 2.5 | ours rxq | 4.52 | 2.38 | 0.41 | 0.47 | 0.19 | 1.06 |
| L39o | 4 | ktquant | 2.00 | 1.34 | 0.21 | 0.37 | 0.07 | - |
| L39o | 4 | ours rxq | 3.60 | 1.50 | 0.41 | 0.44 | 0.18 | 1.06 |
