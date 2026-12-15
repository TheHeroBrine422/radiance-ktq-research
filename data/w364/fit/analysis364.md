## Validation (a): held-out H1-H5 on F2-CX A (fit on 26 D + 6 W mixes)

| model | inside 90 % PI | R² (about held-out mean) | RMSE | PI half-width | REML nll | sa | sb | tau | sx |
|---|---|---|---|---|---|---|---|---|---|
| full:g2 [Omega (pre-registered)] | 5/5 | 0.815 | 0.0158 | ±0.0374 | -86.65 | 0.00033 | 0.35338 | 0.00244 | 0.00959 |
| full:g1 [Omega (pre-registered)] | 5/5 | 0.705 | 0.0199 | ±0.0417 | -79.54 | 0.00054 | 0.51280 | 0.00346 | 0.00640 |
| full:both [Omega (pre-registered)] | 5/5 | 0.867 | 0.0134 | ±0.0327 | -84.36 | 0.00042 | 0.28152 | 0.00197 | 0.00782 |
| band:g2 [Omega (pre-registered)] | 5/5 | 0.606 | 0.0230 | ±0.0601 | -79.97 | 0.00076 | - | - | 0.03020 |
| grad:g2 [Omega (pre-registered)] | 5/5 | 0.625 | 0.0225 | ±0.0443 | -84.84 | - | 0.53149 | - | 0.02263 |
| bandgrad:g2 [Omega (pre-registered)] | 5/5 | 0.751 | 0.0183 | ±0.0446 | -85.24 | 0.00039 | 0.41853 | - | 0.02106 |
| full:g2 [independent per-mix noise (--noomega)] | 5/5 | 0.513 | 0.0256 | ±0.0812 | -79.91 | 0.00040 | 0.25026 | 0.00138 | 0.00695 |
| full:both [independent per-mix noise (--noomega)] | 5/5 | 0.574 | 0.0240 | ±0.0800 | -76.49 | 0.00047 | 0.17236 | 0.00123 | 0.00645 |
| band:g2 [independent per-mix noise (--noomega)] | 5/5 | 0.250 | 0.0318 | ±0.0817 | -77.34 | 0.00084 | - | - | 0.01209 |
| grad:g2 [independent per-mix noise (--noomega)] | 5/5 | 0.345 | 0.0297 | ±0.0747 | -79.47 | - | 0.25488 | - | 0.00802 |
| bandgrad:g2 [independent per-mix noise (--noomega)] | 5/5 | 0.457 | 0.0271 | ±0.0770 | -79.84 | 0.00046 | 0.24278 | - | 0.00738 |

### Predicted vs measured per held-out mix (full:g2, Omega)

| mix | kind | measured y | pred | 90 % PI | inside | band-only pred | grad-only pred |
|---|---|---|---|---|---|---|---|
| H1 | heldout-band | +0.1851 | +0.2011 | [+0.1684, +0.2395] | yes | +0.2062 | +0.2258 |
| H2 | heldout-band | +0.2081 | +0.2167 | [+0.1862, +0.2492] | yes | +0.2334 | +0.2144 |
| H3 | heldout-band | +0.2911 | +0.2781 | [+0.2481, +0.3123] | yes | +0.2663 | +0.2873 |
| H4 | heldout-within | +0.2017 | +0.2290 | [+0.1850, +0.2772] | yes | +0.2324 | +0.2301 |
| H5 | heldout-within | +0.2216 | +0.2205 | [+0.1775, +0.2609] | yes | +0.2248 | +0.2200 |

- band-level H1-H3: full RMSE 0.0129, band-only RMSE 0.0238, grad-only RMSE 0.0239, band+grad RMSE 0.0184

- within-band H4-H5: full RMSE 0.0194, band-only RMSE 0.0218, grad-only RMSE 0.0201, band+grad RMSE 0.0182

- within-band mixes alone (8: W01-W06, H4, H5; see withinband364.py for the GLS): y vs Δ·g2 slope 0.558 (price calibration b), corr 0.405, spread of y 0.0292 vs OLS residual 0.0309; mean bootstrap SE of one mix 0.0344

### What the gradient covariates add (held-out R² / REML, Omega fit)

- band:g2 → bandgrad:g2: R² 0.606 → 0.751; REML nll -79.97 → -85.24; PI half-width 0.0601 → 0.0446
- bandgrad:g2 → full:g2: R² 0.751 → 0.815; REML nll -85.24 → -86.65; PI half-width 0.0446 → 0.0374
- grad:g2 → bandgrad:g2: R² 0.625 → 0.751; REML nll -84.84 → -85.24; PI half-width 0.0443 → 0.0446
- full:g2 → full:both: R² 0.815 → 0.867; REML nll -86.65 → -84.36; PI half-width 0.0374 → 0.0327
- full:g2: c0 +0.2313 ± 0.0193; lam +0.00097 ± 0.00521 per 0.001 bits; b_g2 1.276 ± 0.295; interaction test -0.076 (90 % CI -0.162, -0.004) keep=False
- full:g1: c0 +0.2299 ± 0.0206; lam +0.00098 ± 0.00510 per 0.001 bits; b_g1 0.306 ± 0.259; interaction test -0.283 (90 % CI -0.441, -0.157) keep=False
- full:both: c0 +0.2346 ± 0.0186; lam +0.00080 ± 0.00458 per 0.001 bits; b_g2 1.221 ± 0.258; b_g1 0.264 ± 0.151; interaction test -0.121 (90 % CI -0.211, -0.043) keep=False

### Held-out on F2-XC A (second slice, diagnostic)

| mix | y F2-CX A | y F2-XC A | pred (F2-CX A fit) |
|---|---|---|---|
| H1 | +0.1851 | +0.2059 | +0.2011 |
| H2 | +0.2081 | +0.2137 | +0.2167 |
| H3 | +0.2911 | +0.2691 | +0.2781 |
| H4 | +0.2017 | +0.2291 | +0.2290 |
| H5 | +0.2216 | +0.2387 | +0.2205 |

- slope XC on CX measured 0.57 (corr 0.94); slope XC on predicted 0.80 (corr 0.94); mean offset XC − CX +0.0098

## Band prices (final fit, all 37 mixes, full:g2; 400 joint beta draws)

price = Δ ln KL per +1 trunk-bpw if the band alone is raised (Σ_i β_i · N_trunk / n_band; negative = KL falls with bits); per-K = Σ_i β_i (ln KL per +1 K of every unit in the band). 90 % CI from the draws. g2 only = Σ g2 (the uncalibrated gradient price, b = 1).

| band | units | trunk share | Σβ per K [90 % CI] | price per trunk-bpw [90 % CI] | g2 only (b=1) per trunk-bpw |
|---|---|---|---|---|---|
| attn_k | 16 | 0.3 % | -0.0061 [-0.0133, +0.0013] | -1.774 [-3.866, +0.386] | -2.772 |
| attn_o | 16 | 2.1 % | -0.0094 [-0.0190, +0.0017] | -0.457 [-0.919, +0.083] | -0.367 |
| attn_q | 16 | 4.1 % | +0.0034 [-0.0067, +0.0144] | +0.081 [-0.162, +0.347] | -0.274 |
| attn_v | 16 | 0.3 % | -0.0112 [-0.0197, -0.0023] | -3.258 [-5.702, -0.672] | -2.314 |
| down-d0 | 16 | 5.9 % | -0.0201 [-0.0334, -0.0044] | -0.342 [-0.569, -0.074] | -0.353 |
| down-d1 | 16 | 5.9 % | -0.0538 [-0.0733, -0.0366] | -0.917 [-1.250, -0.625] | -0.639 |
| down-d2 | 16 | 5.9 % | -0.0533 [-0.0693, -0.0363] | -0.909 [-1.182, -0.620] | -0.412 |
| down-d3 | 16 | 5.9 % | -0.0171 [-0.0303, -0.0037] | -0.292 [-0.517, -0.063] | -0.156 |
| gate_up-d0 | 16 | 11.7 % | -0.0452 [-0.0730, -0.0172] | -0.386 [-0.623, -0.147] | -0.433 |
| gate_up-d1 | 16 | 11.7 % | -0.0824 [-0.1175, -0.0537] | -0.703 [-1.002, -0.458] | -0.564 |
| gate_up-d2 | 16 | 11.7 % | -0.0459 [-0.0747, -0.0219] | -0.392 [-0.637, -0.187] | -0.351 |
| gate_up-d3 | 16 | 11.7 % | -0.0362 [-0.0634, -0.0130] | -0.309 [-0.541, -0.111] | -0.207 |
| gdn_out-d0 | 12 | 1.6 % | -0.0112 [-0.0197, -0.0017] | -0.720 [-1.267, -0.113] | -0.724 |
| gdn_out-d1 | 12 | 1.6 % | -0.0085 [-0.0150, -0.0013] | -0.545 [-0.967, -0.085] | -0.724 |
| gdn_out-d2 | 12 | 1.6 % | -0.0216 [-0.0332, -0.0062] | -1.394 [-2.140, -0.402] | -0.456 |
| gdn_out-d3 | 12 | 1.6 % | -0.0013 [-0.0105, +0.0064] | -0.086 [-0.674, +0.412] | -0.307 |
| gdn_qkv-d0 | 12 | 2.6 % | -0.0438 [-0.0549, -0.0302] | -1.693 [-2.123, -1.168] | -0.734 |
| gdn_qkv-d1 | 12 | 2.6 % | -0.0245 [-0.0333, -0.0134] | -0.946 [-1.289, -0.520] | -0.637 |
| gdn_qkv-d2 | 12 | 2.6 % | -0.0178 [-0.0264, -0.0090] | -0.688 [-1.022, -0.350] | -0.260 |
| gdn_qkv-d3 | 12 | 2.6 % | -0.0037 [-0.0129, +0.0042] | -0.144 [-0.501, +0.161] | -0.229 |
| gdn_z-d0 | 12 | 1.6 % | -0.0282 [-0.0405, -0.0152] | -1.815 [-2.612, -0.981] | -0.715 |
| gdn_z-d1 | 12 | 1.6 % | -0.0116 [-0.0184, -0.0038] | -0.746 [-1.185, -0.248] | -0.665 |
| gdn_z-d2 | 12 | 1.6 % | -0.0087 [-0.0169, -0.0019] | -0.560 [-1.086, -0.119] | -0.422 |
| gdn_z-d3 | 12 | 1.6 % | -0.0082 [-0.0157, +0.0003] | -0.526 [-1.012, +0.017] | -0.427 |

- whole trunk: Σβ per K -0.5601 [-0.7939, -0.3601] = ln KL per +1 trunk-bpw at the shipped 2.50.

| family | price per trunk-bpw [90 % CI] |
|---|---|
| attn_k | -1.774 [-3.866, +0.386] |
| attn_o | -0.457 [-0.919, +0.083] |
| attn_q | +0.081 [-0.162, +0.347] |
| attn_v | -3.258 [-5.702, -0.672] |
| down | -0.614 [-0.815, -0.405] |
| gate_up | -0.453 [-0.689, -0.244] |
| gdn_out | -0.692 [-1.004, -0.324] |
| gdn_qkv | -0.866 [-1.113, -0.609] |
| gdn_z | -0.914 [-1.241, -0.574] |

- unit level: β_i per K median -0.00130; |mean|/sd > 2 for 6 / 336 units; between-unit sd of the posterior means 0.00169 vs the mean posterior sd 0.00258
