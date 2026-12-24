# w507 / #492, step s4 decision rule (fixed 12-23, lead's OK, before any s4 run)

Scope: the 0.3M-row shard s0 (cache, exact KL, model mask), V1 2.50 trunk frozen, only the LM head trained; arms of `w507-s4`
(per-token gain + bias, shrinkage toward the original head, LRs extended down, batch 4,096, cosine) and the s3 grid already run.

**"Works"** = for at least one arm, the typical-document ratio (Hodges-Lehmann of per-document log KL ratios, end of run vs the same
head at step 0) has its 95 % document-bootstrap interval entirely below 1 (log ratio below 0)
1. on the curve set (105 documents, 116k rows; read many times), **and**
2. on a second slice of documents no run has read: `slice2-s4.json` (whole documents from training shard s1, which no run has trained on
   or read; picked by seed 5072 before any s4 result; ~100k rows, chat <= half by rows). Read once per arm that passes 1, with that arm's
   end-of-run weights (raw or averaged, whichever passed 1; both if both). Its documents leave the training pool for good.
Each passing arm is also reported with top-1 agreement (pp vs step 0) and the 99th / 99.9th percentile of per-token KL (step 0 vs end), on both
slices; a tail clearly worse blocks it.

**Else** the verdict is **"doesn't work at 0.3M rows, head only, 2.5-bit 27B"**, with what stays untested listed (at least: 1M / 3M rows,
other trunks, rank / correction forms beyond per-token gain + bias, training mixes matched to the judge mix, other seeds).
A low enough LR reads flat by construction (the head barely moves): flat arms at the lowest LRs are reported as "no change", not as evidence.
No 1M runs without the user.
