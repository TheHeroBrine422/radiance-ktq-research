# 480: how much better can HEPH's code get? (lead, 12-22; first look, no search yet)
Data and error measure of #473's screen (`screen486.py` on `exp/w486`): real MXFP4 expert blocks of nemochonk, plain error with the group scales as weights. Not the LDLQ error, not KL. Run in #473's `src/` next to its `sample/`.
- `rd.py`, `rd2.py`: rate-distortion bound (Blahut-Arimoto), same rate in every group. `shape.py`: random tables whose values appear as often as q^t (q = how often a value is worth using).

| error (mean of w1 / w2) | K 3 | K 3.5 |
|---|---|---|
| table form (#451), ring 64 | .0160 | .0050 |
| XOR code (#473), ring 64 / 128 | .0152 / .0141 | .0047 / .0042 |
| **shaped random table, t 0.5 / 0.8, ring 64** | **.0140** | **.0040** |
| **the same, ring 128** | **.0134** | **.0037** |
| bound if all 16 codes are used equally often | .0121 | .0035 |
| bound | .0098 | .0022 |

Values of the weights: |v| = 0 .5 1 1.5 2 3 4 6 in .11 .19 .17 .13 .15 .12 .09 .03 of the places, but the table form and the XOR code use all magnitudes equally often. Open: a table-free form with shaped values, structure on top of it (the XOR code gains 3 to 9 % over a random table with equal use), LDLQ and KL.
