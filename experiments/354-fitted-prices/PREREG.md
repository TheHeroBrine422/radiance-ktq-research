# 354 — pre-registration (written 12-12 before any price pass, fit or read)

## Arms (per size 2.50 / 3.00 / 4.00, each at exactly the shipped trunk bits sum numel x K, menu K_s - 1 .. K_s + 1 in 1/8 steps within [1, 7])
- **fit**: the knapsack on the fitted price model `fit354.json["pick"]` = whichever of M2 (second-order e-curve x family + depth + K interactions + first-order
  move curve) and M3 (M2 + f2s per family + f2s x depth) has the better leave-one-search-round-out R^2 on the search-history pairs. If the fitted
  model's per-unit price curve is not monotone (more bits cheaper) for a unit, the knapsack's convex hull handles it; no hand edits.
- **e2only**: the knapsack on the second-order e-curves alone (weight 1, no fit to the history).
- Control: the shipped pick (existing reads `/data/q27/w343/reads/base2.50`; 3.00 / 4.00 base reads by the same path).

## Reads
run343.py read (qad323 --eval-only, the trainer's a8-int8 forward, bf16 KV, scored gen rows), F2-CX A and F2-XC A; half B never read; F-OOD / LC / LD not read.
Paired per-document HL ratio arm / shipped with a 90 % document-bootstrap CI (ana343 / robust_paired), tail guard per common-1210 (ratio >= 1.5 AND absolute
increase > 0.5 x the pool's median doc KL), absolute KL change next to every ratio.

## Pass rule (per arm, per size)
**pass = HL <= 0.99 with CI upper < 1 on F2-CX A (decides) AND CI upper < 1 on F2-XC A (confirms).** Otherwise: positive but unconfirmed (HL < 1 on F2-CX A,
CI crosses 1 or F2-XC A fails), inconclusive, null (CI covers 1 tightly), negative (CI lower > 1). Byte distance to the shipped pick reported for every arm.

## Data
Price passes: w214's training plan (pool train214 = 20 % of the calib qad pool + xc8k / tr32k chunks; never F2 / LC / LD / verify), cap 262,144 (whole
documents), window 8,192 tokens, state detached between windows, bf16-activation forward. Price model: the V3 search history (#183 coordinator dir v3b),
search-role slices only (s173*, s186*, s190*, s195s*, s195c*: fit / search pool documents); final750, ver3*, t183, t186n dropped.

## Amendment 1 (12-12 ~10:35 AM CT, before any fit on real prices or any read)
- The price model is fitted **per size band** on that band's search-history pairs with that size's pass as the feature source (2.50 arm: pairs of size bands
  2.0–2.75; 3.00: 3.0–3.25; 4.00: 3.5–4.5), so a size's arms do not wait for the other passes. Model pick per band as above (M2 vs M3 by LORO R^2).
- The passes price on importance-sampled segments (p = min(1, rows / 4096) for K +- 1/2, rows / 16384 for the streamed candidates), 45 steps (~340k rows).
- One swj pass per arm (two cards in parallel) instead of one per size.

## Amendment 2 (12-12 ~11:05 AM CT, after a code test of the fit on the 10-step partial 2.50 prices, before the full pass, any final fit or any read)
- The unconstrained ridge gave negative weights (e.g. on attn_k e2 and several f2s families) that the knapsack exploited (200 / 336 units at the menu edge).
  Features are now all non-negative and fall with K (e2 / f2s / naive split by family, depth quartile and K bin; no signed interaction terms) and the fit is
  ridge NNLS (scipy lsq_linear, weights >= 0; the first-order move curve m1 alone is signed), so every fitted price curve falls with K. Ridge grid 1e-2 .. 1e3.
- The fitted arm's model = the best leave-one-round-out R^2 among M1 (e2 x family / depth / K bins), M2 (+ m1) and M3 (+ f2s).
