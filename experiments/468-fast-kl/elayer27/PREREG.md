# E_layer on the 27B: does the layer-local error say more than E_in + E_out about a re-encode? (w481, #468; 12-23, before anything is computed)
**Known beforehand:** all klF reads of these levels, their E_in / E_out, w478's replay (stage A sorts all 16 arms correctly into worse / not worse), the 2B's answer (no: rank agreement 0.94 with E_out). Not known: any layer-local number of the 27B.

## Levels: w438's 17 encodes (K 2.5, no swj), all on disk; the 18th entry, `shipped`, is a read of the mixed-K release without a level here and is left out
KL = klF (130 documents), % against the **mean of the three root encodes** (features against the same mean). klH is not opened.
| kind | arms | worse? |
|---|---|---|
| root seeds | root, root-s1, root-s2 | no |
| old loop's encoders | p0122, p0205-s0, p0205-s1 | no |
| no psp | root-nopsp, root2-s0, root2-s1 | yes |
| dials to K 2.25 | dial-attn, dial-gdn, dial-gu, dial-down | yes |
| one-sided (no H_out) | onesided | yes |
| SwiGLU H_out | eactA, eactC | yes |
| broken | p0107 (KL x11) | not in any fit; must come out as worst |

"Worse" is set by kind, from the known KL (every kind's mean is above +2 %).

## Measurement
Each layer runs with the level's weights on the **bf16 model's own input** to that layer; d = output - bf16 output, u = bf16 output - input (the layer's update), all positions except each document's first. Per layer:
**full** = sum d^2 / sum u^2; **sys** = the part a per-channel mean + gain on u explains (w459's definition); **rand** = the rest. A level's number = sum over the 64 layers.
Documents (`eslice481.py`): ~40k tokens, whole documents of at most 4,096 tokens from w309's xgap set (Hessian statistics of other documents; not in calib, so not in the encoder's Hessians). Left out: more than 30 % of 8-token shingles in calib or in a judge slice (J, t27).

## Comparison
Baseline **E_in + E_out** (off-sample, w450's `metrics-x`, bn1920 H_out), fitted; beside it the fixed 0.288 / 1.091. **E_layer candidates: LL (full, one slope) = primary; LL-sr (sys + rand, two slopes) = second; E + LL (E_in + E_out + full) = does it add?** Slopes >= 0; no intercept, because everything is relative to the roots' mean.
All predictions **leave one kind out**. 16 arms (p0107 apart), the three root encodes included.
Noise: 10,000 draws; each draws klF's documents again (paired over the arms) and adds one encode's luck (sd 1.16 %, w478) to every arm; the fits are repeated in each draw.
1. **Worse / not worse** (10 arms worse, 6 not): area under the curve of the raw score. **The baseline probably has 1.0 already, so no gain is possible here;** a lower value for LL would speak against it.
2. **Order:** Spearman of the left-out predictions with KL, over 16 arms and over the 13 without root seeds.
3. **Error:** RMSE of the left-out predictions.
- **Worth adding** = a candidate beats the baseline on 2 or 3 in >= 95 % of the draws and is not worse on 1.
- **Says nothing new** = no candidate reaches 80 % on 2 or 3, or LL and E_out agree at rank correlation >= 0.9 and no candidate reaches 95 %.
- **Cannot tell** = everything else.
Reported besides, no verdict: the refitted c_in / c_out with each kind left out, and what they predict for the root seeds, p0122, p0205 and p0107.

**Added 12-23 ~4:20 AM CT, after the no-card refit of E_in + E_out, before any layer-local number exists:** with the dials left out the refit falls apart (RMSE 5.96 %), while the fixed 2B constants 0.288 / 1.091 do better here (2.91 %; Spearman 0.92). Beating only the refit would be too easy.
**So a candidate must beat BOTH the refitted and the fixed baseline by the same marks.** (Arm counts above corrected: 16 arms, 10 worse, 6 not.)
