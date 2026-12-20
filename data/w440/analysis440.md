### all 886 docs (K+K2+K3): 886 docs, 782643 scored rows

| seed | KL pre | KL post | pooled gain | mean per-doc log gain | gain 95 % CI (pooled) |
|---|---|---|---|---|---|
| s0 | 0.12443 | 0.10524 | -15.42 % | -17.29 % | [-16.16 %, -14.52 %] |
| s1 | 0.12402 | 0.10673 | -13.94 % | -15.78 % | [-14.97 %, -12.53 %] |
| s2 | 0.12539 | 0.10674 | -14.87 % | -15.17 % | [-16.11 %, -13.00 %] |
| s3 | 0.12495 | 0.10635 | -14.89 % | -16.51 % | [-16.01 %, -13.22 %] |

| spread across seeds | pre | post | post / pre | 95 % CI of ratio |
|---|---|---|---|---|
| whole-model CV of pooled KL | 0.48 % | 0.66 % | 1.389 | [0.143, 2.906] |
| per-doc sd of ln(KL_i / KL_j), mean over pairs | 15.33 % | 14.15 % | 0.923 | [0.832, 1.041] |
| whole-model (max - min) / mean | 1.09 % | 1.41 % | 1.288 | [0.146, 2.918] |
| per-doc sd over seeds of ln KL | 8.14 % | 7.69 % | 0.945 | [0.906, 0.985] |

Unluckier gains more? per-document slope of g = ln(post / pre) on d = ln(pre) - seed mean: **-0.404** [-0.493, -0.293] (negative = the higher-pre encode gains more); seed-level slope (n = 4): -0.660; seed deviation of pooled pre KL vs seed mean: s0 -0.22 %, s1 -0.54 %, s2 +0.55 %, s3 +0.20 %

### K only (150 docs): 150 docs, 156549 scored rows

| seed | KL pre | KL post | pooled gain | mean per-doc log gain | gain 95 % CI (pooled) |
|---|---|---|---|---|---|
| s0 | 0.13398 | 0.11428 | -14.70 % | -17.04 % | [-17.42 %, -11.78 %] |
| s1 | 0.13723 | 0.12122 | -11.67 % | -15.43 % | [-15.66 %, -6.86 %] |
| s2 | 0.13754 | 0.12088 | -12.11 % | -15.38 % | [-17.27 %, -5.58 %] |
| s3 | 0.13619 | 0.11925 | -12.44 % | -16.95 % | [-17.06 %, -7.00 %] |

| spread across seeds | pre | post | post / pre | 95 % CI of ratio |
|---|---|---|---|---|
| whole-model CV of pooled KL | 1.18 % | 2.69 % | 2.277 | [0.325, 3.063] |
| per-doc sd of ln(KL_i / KL_j), mean over pairs | 11.88 % | 12.14 % | 1.022 | [0.934, 1.111] |
| whole-model (max - min) / mean | 2.61 % | 5.83 % | 2.231 | [0.334, 3.053] |
| per-doc sd over seeds of ln KL | 7.18 % | 7.35 % | 1.023 | [0.952, 1.096] |

Unluckier gains more? per-document slope of g = ln(post / pre) on d = ln(pre) - seed mean: **-0.382** [-0.534, -0.239] (negative = the higher-pre encode gains more); seed-level slope (n = 4): +1.267; seed deviation of pooled pre KL vs seed mean: s0 -1.66 %, s1 +0.73 %, s2 +0.96 %, s3 -0.03 %

### K2 only: 236 docs, 230392 scored rows

| seed | KL pre | KL post | pooled gain | mean per-doc log gain | gain 95 % CI (pooled) |
|---|---|---|---|---|---|
| s0 | 0.12840 | 0.10806 | -15.83 % | -18.77 % | [-16.71 %, -14.93 %] |
| s1 | 0.12715 | 0.10813 | -14.95 % | -16.78 % | [-15.74 %, -14.12 %] |
| s2 | 0.13013 | 0.10898 | -16.25 % | -15.46 % | [-17.11 %, -15.33 %] |
| s3 | 0.12915 | 0.10823 | -16.20 % | -17.16 % | [-17.02 %, -15.27 %] |

| spread across seeds | pre | post | post / pre | 95 % CI of ratio |
|---|---|---|---|---|
| whole-model CV of pooled KL | 0.98 % | 0.39 % | 0.402 | [0.189, 1.036] |
| per-doc sd of ln(KL_i / KL_j), mean over pairs | 18.06 % | 15.48 % | 0.857 | [0.748, 0.987] |
| whole-model (max - min) / mean | 2.32 % | 0.85 % | 0.366 | [0.182, 1.024] |
| per-doc sd over seeds of ln KL | 9.15 % | 8.28 % | 0.905 | [0.838, 0.974] |

Unluckier gains more? per-document slope of g = ln(post / pre) on d = ln(pre) - seed mean: **-0.452** [-0.569, -0.292] (negative = the higher-pre encode gains more); seed-level slope (n = 4): -0.683; seed deviation of pooled pre KL vs seed mean: s0 -0.24 %, s1 -1.21 %, s2 +1.11 %, s3 +0.35 %

### K3 only: 500 docs, 395702 scored rows

| seed | KL pre | KL post | pooled gain | mean per-doc log gain | gain 95 % CI (pooled) |
|---|---|---|---|---|---|
| s0 | 0.11834 | 0.10002 | -15.48 % | -16.66 % | [-16.20 %, -14.80 %] |
| s1 | 0.11698 | 0.10018 | -14.36 % | -15.42 % | [-15.00 %, -13.71 %] |
| s2 | 0.11782 | 0.09984 | -15.26 % | -14.97 % | [-15.81 %, -14.70 %] |
| s3 | 0.11806 | 0.10016 | -15.17 % | -16.07 % | [-15.86 %, -14.52 %] |

| spread across seeds | pre | post | post / pre | 95 % CI of ratio |
|---|---|---|---|---|
| whole-model CV of pooled KL | 0.50 % | 0.16 % | 0.317 | [0.163, 2.027] |
| per-doc sd of ln(KL_i / KL_j), mean over pairs | 14.82 % | 14.03 % | 0.947 | [0.797, 1.116] |
| whole-model (max - min) / mean | 1.15 % | 0.35 % | 0.300 | [0.159, 1.995] |
| per-doc sd over seeds of ln KL | 7.95 % | 7.51 % | 0.945 | [0.890, 1.000] |

Unluckier gains more? per-document slope of g = ln(post / pre) on d = ln(pre) - seed mean: **-0.374** [-0.505, -0.199] (negative = the higher-pre encode gains more); seed-level slope (n = 4): -1.117; seed deviation of pooled pre KL vs seed mean: s0 +0.46 %, s1 -0.70 %, s2 +0.02 %, s3 +0.22 %

