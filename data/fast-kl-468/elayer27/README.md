## The levels

| arm | kind | KL % | E_in % | E_out % | LL % | sys % | rand % |
|---|---|---|---|---|---|---|---|
| root | root seeds | +0.27 | +0.00 | -0.00 | +0.00 | -0.02 | +0.01 |
| root-s1 | root seeds | -0.90 | -0.00 | -0.01 | -0.02 | -0.17 | -0.01 |
| root-s2 | root seeds | +0.63 | +0.00 | +0.01 | +0.02 | +0.19 | -0.00 |
| p0122 | old loop | -0.85 | +0.04 | -0.46 | -0.49 | -2.66 | -0.27 |
| p0205-s0 | old loop | +0.04 | +0.03 | -0.53 | -0.54 | -2.58 | -0.33 |
| p0205-s1 | old loop | -0.58 | +0.03 | -0.53 | -0.54 | -2.71 | -0.33 |
| root-nopsp | no psp | +4.31 | +1.66 | +1.64 | +1.53 | +2.93 | +1.38 |
| root2-s0 | no psp | +3.56 | +1.66 | +1.64 | +1.52 | +2.97 | +1.38 |
| root2-s1 | no psp | +1.30 | +1.66 | +1.63 | +1.54 | +3.12 | +1.38 |
| dial-attn | dials | +2.31 | +3.69 | +3.56 | +2.95 | +5.33 | +2.72 |
| dial-gdn | dials | +11.20 | +14.53 | +13.66 | +9.61 | +21.46 | +8.41 |
| dial-gu | dials | +20.50 | +21.02 | +9.08 | +15.48 | +37.44 | +13.26 |
| dial-down | dials | +13.01 | +1.57 | +15.07 | +13.37 | +18.88 | +12.81 |
| onesided | one-sided | +5.78 | -11.00 | +11.93 | +1.60 | +0.57 | +1.70 |
| eactA | SwiGLU H_out | +5.19 | +1.31 | +2.42 | -1.40 | -2.60 | -1.28 |
| eactC | SwiGLU H_out | +3.52 | -0.24 | +2.27 | +5.18 | +7.56 | +4.94 |
| p0107 | broken | +1034.11 | +318.02 | +317.74 | +324.02 | +1486.62 | +206.54 |

## Left-out predictions against KL (16 arms; 'no change' has RMSE 7.20 %)

| score | area under the curve, worse / not | Spearman, all | Spearman without root seeds | RMSE % | draws in which it beats the refitted E_in + E_out: Spearman / without seeds / RMSE | ... beats the fixed 0.288 / 1.091 |
|---|---|---|---|---|---|---|
| E_in + E_out | 1.00 | 0.91 | 0.87 | 5.96 | - | 18 % / 21 % / 14 % |
| E_in + E_out, encoder's own documents | 1.00 | 0.91 | 0.88 | 3.85 | 59 % / 72 % / 95 % | 23 % / 31 % / 31 % |
| E_out | 1.00 | 0.91 | 0.86 | 4.38 | 63 % / 59 % / 68 % | 9 % / 6 % / 1 % |
| LL | 0.90 | 0.71 | 0.65 | 2.90 | 5 % / 11 % / 82 % | 0 % / 1 % / 44 % |
| LL-sr | 0.90 | 0.67 | 0.59 | 3.13 | 3 % / 5 % / 83 % | 0 % / 1 % / 38 % |
| E + LL | 1.00 | 0.59 | 0.57 | 6.22 | 1 % / 2 % / 1 % | 0 % / 1 % / 8 % |
| 0.288 / 1.091, not refitted | 1.00 | 0.92 | 0.89 | 2.91 | 79 % / 76 % / 86 % | - |

Rank agreement over the 15 arms: LL with E_in 0.39; LL with E_out 0.79; without root seeds LL with E_out 0.75. Systematic share of the root's error 9.2 %.

## c_in / c_out for E_in + E_out (other documents), one kind left out

| left out | c_in | c_out | predicted for the left-out arms (real KL) |
|---|---|---|---|
| nothing | 0.43 [0.34, 0.52] | 0.77 [0.62, 0.93] | p0107 +382 (+1034) |
| root seeds | 0.43 | 0.77 | root -0.00 (+0.27); root-s1 -0.01 (-0.90); root-s2 +0.01 (+0.63) |
| old loop | 0.43 | 0.77 | p0122 -0.34 (-0.85); p0205-s0 -0.40 (+0.04); p0205-s1 -0.40 (-0.58) |
| no psp | 0.43 | 0.76 | root-nopsp +1.96 (+4.31); root2-s0 +1.96 (+3.56); root2-s1 +1.96 (+1.30) |
| dials | 0.86 | 1.29 | dial-attn +7.77 (+2.31); dial-gdn +30.13 (+11.20); dial-gu +29.82 (+20.50); dial-down +20.77 (+13.01) |
| one-sided | 0.52 | 0.67 | onesided +2.29 (+5.78) |
| SwiGLU H_out | 0.43 | 0.75 | eactA +2.39 (+5.19); eactC +1.61 (+3.52) |
| today (2B) | 0.29 | 1.09 | root-s1 -0.01 (-0.90); root-s2 +0.01 (+0.63); p0122 -0.49 (-0.85); p0205-s0 -0.57 (+0.04); p0205-s1 -0.57 (-0.58); p0107 +438 (+1034) |
