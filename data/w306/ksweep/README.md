# K sweep of the free-then-requant tensor (L44 down, 2.50 level; lead 12-07, rqk306.py)
Each arm = the release's 2.50 level with ONLY L44 down re-encoded at K (production quantizer) from the original weight (orig) or from
the 10M-row lr 1e-4 trained weight (L10M); j217 read (166 docs), paired vs BASE (the release = orig-K2.5, reproduced exactly).
HL = per-document Hodges-Lehmann ratio on the clean odd half (83 docs), 90 % bootstrap; RoM = ratio of means, odd half.

| arm | mean KL/row (all 166) | HL vs BASE, odd [90 %] | RoM odd |
|---|---|---|---|
| orig-K2   | 0.04823 | 1.0063 [1.0033, 1.0088] | 1.0054 |
| orig-K2.5 | 0.04753 | 1 (= BASE) | 1 |
| orig-K3   | 0.04822 | 0.9976 [0.9958, 0.9997] | 0.9999 |
| orig-K3.5 | 0.04829 | 0.9971 [0.9950, 0.9996] | 0.9989 |
| L10M-K2   | 0.04420 | 0.9702 [0.9629, 0.9779] | 0.9717 |
| L10M-K2.5 | 0.04391 | 0.9654 [0.9579, 0.9731] | 0.9689 |
| L10M-K3   | 0.04387 | 0.9651 [0.9586, 0.9726] | 0.9664 |
| L10M-K3.5 | 0.04385 | 0.9640 [0.9568, 0.9700] | 0.9650 |
