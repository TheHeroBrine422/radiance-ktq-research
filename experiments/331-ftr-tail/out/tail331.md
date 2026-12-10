# tail331 report

- base check cx: max |w316 base - w323 base| / kl = 0.00e+00
- on-s0 (refit-on seed 0 = shipped bytes) vs base cx: max rel 2.03e-01
- base check xc: max |w316 base - w323 base| / kl = 0.00e+00
- on-s0 (refit-on seed 0 = shipped bytes) vs base xc: max rel 1.15e-01

arms: 70 rq, 71 dense, 8 ctl, seed refs ['w323/mix2.50-on-s1', 'w323/mix2.50-off-s0', 'w323/mix2.50-off-s1']

## pool cxA (150 docs)

- rq arms: docs > 1.5x per arm: mean 4.4, max 11; docs ever > 1.5x in any rq arm: 17; > 1.5x in >= 25 % of rq arms: 7
- seed refs: docs > 1.5x per arm: mean 5.7, max 9; > 1.2x mean 10.0
- ctl (bf16 window, untrained): docs > 1.5x per arm: mean 2.4, max 4; > 1.2x mean 6.9
- dense: docs > 1.5x per arm: mean 4.5, max 11; > 1.2x mean 7.5
- recurrence: Spearman of mean log r, w316 arms (18) vs w323 arms (52): 0.948; pairwise rq-arm Spearman median 0.526 [IQR 0.426, 0.629]; seed-ref pairs 0.009, 0.974, 0.036
- base luck: Spearman(mean FTR log r, mean seed-ref log r) = 0.335; with ctl mean log r = 0.237; seed vs ctl = 0.295
- vs the seed-averaged reference (base + 3 re-encodes): docs > 1.5x per arm mean 6.0 (vs base 4.4)

### by kind / category (cxA): docs, mean log r rq (×100), share of all rq blow-up events (>1.5x), base KL/row

| kind | docs | mean log r ×100 | blow-up events (share) | median base KL/row | median scored rows |
|---|---|---|---|---|---|
| chat | 55 | -6.89 | 308 (100 %) | 0.0603 | 344 |
| text | 95 | -2.29 | 0 (0 %) | 0.0447 | 1120 |

| category | docs | mean log r ×100 | blow-up events (share) | median base KL/row | median scored rows |
|---|---|---|---|---|---|
| chat | 35 | -3.75 | 262 (85 %) | 0.0790 | 578 |
| tools | 18 | -13.16 | 46 (15 %) | 0.0251 | 123 |
| code | 28 | -2.39 | 0 (0 %) | 0.0240 | 1169 |
| agentic | 1 | -3.02 | 0 (0 %) | 0.0145 | 1486 |
| books | 4 | -2.98 | 0 (0 %) | 0.0323 | 2143 |
| science | 3 | -2.03 | 0 (0 %) | 0.0424 | 7168 |
| reasoning | 1 | -7.76 | 0 (0 %) | 0.0178 | 13498 |
| web | 12 | -2.32 | 0 (0 %) | 0.0480 | 1568 |
| textbook | 1 | -3.23 | 0 (0 %) | 0.0271 | 8591 |
| legal | 1 | -1.98 | 0 (0 %) | 0.0419 | 8549 |
| encyclopedic | 5 | -1.96 | 0 (0 %) | 0.0554 | 382 |
| multilingual | 32 | -2.07 | 0 (0 %) | 0.0748 | 642 |
| math | 4 | -1.97 | 0 (0 %) | 0.0338 | 1389 |
| qa | 5 | -3.23 | 0 (0 %) | 0.0384 | 582 |

- Spearman(mean FTR log r, log scored rows) = 0.076; with base KL/row = -0.035; |log r| seed spread vs log rows = -0.345
- Spearman(n_gt1.5_rq, log rows) = -0.075

### recurring-bad documents cxA (top 20 by # rq arms > 1.5x, of 70)

| doc | source | kind | tokens | scored rows | base KL/row | # rq > 1.5x | # rq > 1.2x | median r rq | mean r dense | seed-ref r (mean / max) | ctl r | # > 1.5x vs seed-avg ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f314-cx-0171 | oasst2 | chat | 703 | 637 | 0.0499 | 59 | 67 | 2.051 | 2.624 | 2.057 / 2.941 | 1.016 | 24 |
| f314-cx-0049 | wildchat | chat | 3636 | 2310 | 0.0790 | 51 | 62 | 1.980 | 2.266 | 0.822 / 1.044 | 0.954 | 60 |
| f314-cx-0046 | wildchat | chat | 3891 | 1734 | 0.0852 | 48 | 62 | 1.763 | 1.768 | 0.693 / 1.287 | 0.933 | 62 |
| f314-cx-0033 | wildchat | chat | 6497 | 4105 | 0.2029 | 37 | 46 | 1.565 | 1.908 | 0.801 / 0.999 | 0.946 | 44 |
| f314-cx-0120 | oasst2 | chat | 1309 | 1149 | 0.0925 | 27 | 34 | 1.176 | 1.454 | 1.746 / 2.469 | 0.991 | 13 |
| f314-cx-0037 | wildchat | chat | 4980 | 4623 | 0.1116 | 22 | 31 | 1.110 | 1.402 | 0.947 / 1.048 | 1.018 | 23 |
| f314-cx-0229 | hermes-fc/json_mode_singleturn | chat | 385 | 70 | 0.0095 | 19 | 27 | 1.125 | 1.375 | 1.655 / 2.232 | 1.605 | 16 |
| f314-cx-0211 | hermes-fc/json_mode_singleturn | chat | 441 | 82 | 0.0073 | 12 | 24 | 1.105 | 1.212 | 2.070 / 3.475 | 1.448 | 7 |
| f314-cx-0165 | oasst2 | chat | 740 | 578 | 0.1067 | 9 | 11 | 0.765 | 0.827 | 0.775 / 1.041 | 1.176 | 11 |
| f314-cx-0155 | hermes-fc/json_mode_agentic | chat | 830 | 223 | 0.0035 | 6 | 29 | 1.149 | 1.123 | 1.399 / 1.604 | 1.471 | 1 |
| f314-cx-0255 | hermes-fc/json_mode_singleturn | chat | 284 | 45 | 0.0175 | 6 | 10 | 0.693 | 0.681 | 0.475 / 0.926 | 0.829 | 29 |
| f314-cx-0191 | wildchat | chat | 561 | 275 | 0.0437 | 3 | 21 | 1.130 | 1.155 | 0.969 / 0.981 | 0.931 | 3 |
| f314-cx-0100 | oasst2 | chat | 1523 | 1474 | 0.0603 | 2 | 4 | 0.919 | 0.953 | 1.086 / 1.196 | 1.017 | 2 |
| f314-cx-0177 | wildchat | chat | 648 | 575 | 0.0748 | 2 | 4 | 0.818 | 0.870 | 0.958 / 1.010 | 1.054 | 2 |
| f314-cx-0207 | when2call | chat | 454 | 26 | 0.0282 | 2 | 5 | 0.828 | 0.841 | 2.022 / 2.937 | 1.218 | 0 |
| f314-cx-0125 | oasst2 | chat | 1266 | 1246 | 0.0677 | 2 | 4 | 0.777 | 0.827 | 0.942 / 1.003 | 0.949 | 2 |
| f314-cx-0185 | glaive-fc-v2 | chat | 582 | 125 | 0.0250 | 1 | 3 | 0.736 | 0.745 | 0.664 / 0.984 | 0.945 | 5 |
| f314-cx-0295 | wildchat | chat | 78 | 30 | 0.0050 | 0 | 13 | 1.082 | 1.081 | 1.042 / 1.156 | 1.006 | 0 |
| f314-cx-0278 | the-stack-smol-xl | text | 180 | 179 | 0.0286 | 0 | 6 | 1.035 | 1.049 | 1.081 / 1.139 | 0.960 | 0 |
| f314-cx-0299 | aya_dataset | chat | 44 | 25 | 0.1104 | 0 | 0 | 1.034 | 1.031 | 0.996 / 1.029 | 1.002 | 0 |

## pool xcA (152 docs)

- rq arms: docs > 1.5x per arm: mean 0.0, max 1; docs ever > 1.5x in any rq arm: 2; > 1.5x in >= 25 % of rq arms: 0
- seed refs: docs > 1.5x per arm: mean 3.7, max 6; > 1.2x mean 7.7
- ctl (bf16 window, untrained): docs > 1.5x per arm: mean 0.0, max 0; > 1.2x mean 1.0
- dense: docs > 1.5x per arm: mean 0.0, max 1; > 1.2x mean 0.5
- recurrence: Spearman of mean log r, w316 arms (18) vs w323 arms (52): 0.965; pairwise rq-arm Spearman median 0.668 [IQR 0.587, 0.744]; seed-ref pairs 0.108, 0.967, 0.139
- base luck: Spearman(mean FTR log r, mean seed-ref log r) = 0.164; with ctl mean log r = 0.349; seed vs ctl = 0.155
- vs the seed-averaged reference (base + 3 re-encodes): docs > 1.5x per arm mean 0.0 (vs base 0.0)

### by kind / category (xcA): docs, mean log r rq (×100), share of all rq blow-up events (>1.5x), base KL/row

| kind | docs | mean log r ×100 | blow-up events (share) | median base KL/row | median scored rows |
|---|---|---|---|---|---|
| chat | 39 | -16.74 | 3 (100 %) | 0.0361 | 1115 |
| text | 113 | -3.59 | 0 (0 %) | 0.0390 | 986 |

| category | docs | mean log r ×100 | blow-up events (share) | median base KL/row | median scored rows |
|---|---|---|---|---|---|
| tools | 14 | -28.57 | 3 (100 %) | 0.0188 | 180 |
| long | 4 | -4.65 | 0 (0 %) | 0.0370 | 13059 |
| reasoning | 9 | -11.55 | 0 (0 %) | 0.0206 | 4206 |
| science | 4 | -2.89 | 0 (0 %) | 0.0304 | 7352 |
| multilingual | 21 | -2.35 | 0 (0 %) | 0.0838 | 986 |
| books | 5 | -3.07 | 0 (0 %) | 0.0458 | 8191 |
| math | 12 | -4.57 | 0 (0 %) | 0.0420 | 1649 |
| code | 27 | -3.08 | 0 (0 %) | 0.0237 | 1020 |
| web | 20 | -3.65 | 0 (0 %) | 0.0357 | 737 |
| chat | 15 | -9.30 | 0 (0 %) | 0.0484 | 1180 |
| encyclopedic | 7 | -8.12 | 0 (0 %) | 0.0614 | 708 |
| qa | 11 | -2.82 | 0 (0 %) | 0.0343 | 712 |
| legal | 3 | -7.30 | 0 (0 %) | 0.0439 | 1637 |

- Spearman(mean FTR log r, log scored rows) = 0.069; with base KL/row = 0.112; |log r| seed spread vs log rows = -0.465
- Spearman(n_gt1.5_rq, log rows) = -0.128

### recurring-bad documents xcA (top 20 by # rq arms > 1.5x, of 70)

| doc | source | kind | tokens | scored rows | base KL/row | # rq > 1.5x | # rq > 1.2x | median r rq | mean r dense | seed-ref r (mean / max) | ctl r | # > 1.5x vs seed-avg ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f314-xc-0086 | hermes-fc | chat | 1947 | 622 | 0.0224 | 2 | 14 | 0.891 | 0.944 | 2.397 / 4.609 | 1.006 | 0 |
| f314-xc-0173 | when2call | chat | 825 | 29 | 0.0498 | 1 | 2 | 0.454 | 0.491 | 0.611 / 0.906 | 0.830 | 2 |
| f314-xc-0256 | finemath-4plus | text | 403 | 402 | 0.0439 | 0 | 4 | 1.010 | 1.041 | 1.033 / 1.083 | 0.994 | 0 |
| f314-xc-0171 | when2call | chat | 833 | 32 | 0.0361 | 0 | 6 | 1.044 | 1.018 | 1.339 / 1.512 | 1.065 | 0 |
| f314-xc-0265 | stackv2-edu | text | 368 | 367 | 0.0149 | 0 | 0 | 1.029 | 1.027 | 0.898 / 1.036 | 0.977 | 0 |
| f314-xc-0298 | wildchat | chat | 157 | 99 | 0.0365 | 0 | 0 | 1.006 | 1.004 | 1.085 / 1.130 | 1.005 | 0 |
| f314-xc-0300 | fineweb2-hq/tur_Latn | text | 148 | 147 | 0.0912 | 0 | 0 | 1.005 | 1.008 | 0.961 / 1.040 | 1.013 | 0 |
| f314-xc-0249 | stackexchange | text | 433 | 432 | 0.0421 | 0 | 0 | 1.007 | 1.004 | 0.989 / 0.997 | 1.016 | 0 |
| f314-xc-0112 | smoltalk2/everyday | chat | 1536 | 1454 | 0.0644 | 0 | 1 | 0.976 | 1.002 | 1.112 / 1.181 | 0.989 | 0 |
| f314-xc-0166 | stackv2-edu | text | 888 | 887 | 0.0230 | 0 | 0 | 1.004 | 0.999 | 1.135 / 1.249 | 0.973 | 0 |
| f314-xc-0190 | fineweb-edu | text | 719 | 718 | 0.0327 | 0 | 0 | 1.001 | 0.997 | 0.967 / 1.001 | 0.964 | 0 |
| f314-xc-0129 | stackv2-edu | text | 1292 | 1291 | 0.0229 | 0 | 0 | 1.003 | 0.997 | 0.942 / 1.020 | 0.954 | 0 |
| f314-xc-0062 | the-stack-smol-xl | text | 2457 | 2456 | 0.0215 | 0 | 0 | 0.996 | 0.995 | 1.092 / 1.142 | 0.969 | 0 |
| f314-xc-0111 | stackv2-edu | text | 1550 | 1549 | 0.0191 | 0 | 0 | 0.998 | 0.995 | 0.972 / 0.990 | 0.971 | 0 |
| f314-xc-0118 | the-stack-smol-xl | text | 1452 | 1451 | 0.0371 | 0 | 0 | 0.996 | 0.990 | 1.106 / 1.197 | 0.961 | 0 |
| f314-xc-0160 | stackv2-edu | text | 928 | 927 | 0.0255 | 0 | 0 | 0.994 | 0.994 | 0.877 / 0.997 | 0.978 | 0 |
| f314-xc-0253 | wikimedia | text | 422 | 421 | 0.0301 | 0 | 0 | 0.993 | 0.990 | 1.021 / 1.031 | 0.960 | 0 |
| f314-xc-0067 | smoltalk2/multilingual | chat | 2349 | 2199 | 0.0411 | 0 | 4 | 0.978 | 0.990 | 1.101 / 1.178 | 0.977 | 0 |
| f314-xc-0148 | wikipedia/hi | text | 1067 | 1066 | 0.0600 | 0 | 0 | 0.993 | 0.990 | 1.088 / 1.146 | 0.995 | 0 |
| f314-xc-0261 | fineweb-edu | text | 380 | 379 | 0.0595 | 0 | 0 | 0.997 | 0.990 | 0.934 / 1.005 | 0.942 | 0 |

