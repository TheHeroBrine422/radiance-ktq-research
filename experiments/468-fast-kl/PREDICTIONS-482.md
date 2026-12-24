# Predictions for w482's 2B encodes (w481, committed 12-22 before any of these encodes exists and before any of their KL is read)

State when written: w482's queue has run three smoke chunks; the only 2B encode begun is `e0035-s4`, layers 0-3. No KL of a new encode exists. All numbers: pooled KL change in % against the mean of the root's seeds, K + K2 + K3, without swj unless said.

## 1. Family and layer dials (from the gradient statistics, no constant fitted to KL)
| known dial (K 2.5 -> 3) | this method | real KL | E_out ratio of its tensors |
|---|---|---|---|
| dial-attn-300 (24 tensors) | -4.1 % | -2.8 ± 0.2 % | 0.50 |
| dial-down-300 (24 tensors) | -13.5 % | -13.6 ± 0.7 % | 0.50 |
| dial-gdn-300 (54 tensors) | -14.7 % | -17.6 ± 0.3 % | 0.50 |
| dial-gu-300 (48 tensors) | -17.8 % | -22.3 ± 0.6 % | 0.50 |

Energy ratio used: K 3 = 0.499, K 2 = 2.003. Families: ['attn_k', 'attn_output', 'attn_qg', 'attn_v', 'ffn_down', 'ffn_gate', 'ffn_up', 'ssm_out', 'ssm_qkv', 'ssm_z']

| arm | tensors | share of the KL | predicted at K 3 | predicted at K 2 |
|---|---|---|---|---|
| d-attnout | 6 | 4.5 % | -2.3 % | +4.5 % |
| d-ssmout | 18 | 14.5 % | -7.2 % | +14.5 % |
| d-ssmoutL0 | 1 | 4.8 % | -2.4 % | +4.8 % |
| d-L0 | 6 | 13.2 % | -6.6 % | +13.2 % |

Expected accuracy: within a third of the number (the four known dials miss by +46, -1, -16, -20 %). The K 3 arms are the firmer half: at K 2 the errors are larger and KL may grow faster than the energy.
The first-order dial at the student gives layer 0 17 % of the KL instead of 13 % (-8.5 / +17 %). If `d-L0` lands nearer to that, the gradient at the student is the better price.

## 2. Full re-encodes: numbers now (judgement, not an estimate)
| arm | expected mean over its seeds | reason |
|---|---|---|
| e0035-s4 / s5 / s6 (H_out floor) | -0.3, between -0.9 and +0.3 | seed 1 read -0.56 ± 0.48; the earlier -0.9 ± 0.3 was picked out of many, so I shrink it |
| t5-fl025 / fl050 / fl100 | -0.2 / -0.3 / -0.2, each ± 0.6 | same change as e0035 at three strengths |
| t5-sigq (damping x1/4), t5-sig4 (x4) | 0.0 ± 0.7; +0.3 ± 1.0 | nothing measured on the 2B |
| t5-hq4 (94 documents), t5-hq16 (24 documents) | +0.4 ± 0.6; +2 ± 1.5 | fewer rows in the Hessian can only hurt; size guessed |
| p0120-s0 | 0.0 ± 0.5 | its other four encodes average +0.07; the encode's own luck is 0.47 |

These are for the record only. **The estimates themselves cannot be made before an encode exists.** The development set says they will not resolve such changes (section 3).

## 3. The estimate's own predictions: rule frozen now, numbers as soon as the encodes exist
- Code: `est482.sh` (card, about 50 s an encode) and `est482.py` (this commit). Primary F-coh (a), second F-diag (a), against the mean of the 12 null-cluster encodes, because one root encode carries 1.2-2.3 % of luck.
- **Expected outcome, stated now: they fail for arms with |KL| below about 2 %.** On the development set neither follows the KL of the same encode (correlation -0.15 / -0.02 over 36 encodes).
- For the scale edits (`e0035-s4..6` with swj against without): D2doc needs gradients at each encode, which do not exist. No prediction beyond the root's own: adding swj -6.0 ± 1.0 %.
