# w358 (#346) pre-registration — priors on the V3 search's proposed moves (written 12-13, before any recall / ordering number was computed)

What was looked at before this file: counts only (3,662 moves with a stage-1 decision; 689 at sizes 2.0–2.75, of which 557 change trunk tensors only; 434 at 3.0–3.25;
share with z ≤ −1 about 19 % / 13 %; document-half labels exist). No prior was scored, no ranking built.

## Data (fit / search-role slices only; no judge pool, no half B of F-CX / F-XC)
- Moves: every submitted candidate of kind pair / block / partial / solve / thompson / explore / manual of the #183 driver (`lead-srch/run/drv/state.jsonl` + `assign/`) with a
  stage-1 decision or tentative event (stale dropped), compared with its recorded `ref` (the incumbent / pool member at submit time). `build358.py` → `data/w358/moves358.npz`.
  Move = K change of the 336 trunk units between candidate and ref. **Primary set P: trunk-only moves at sizes 2.0–2.75** (the 2.50 price pass band). Secondary set S: trunk-only at
  3.0–3.25 (3.00 pass; w354's fit found no learnable signal there — expected null). Moves that also change head / embedding are reported separately (priors blind to them).
- Rounds = slice families s173 / s186 / s190 / s195s (the proposal slices; s195c slices carry only confirmation evals). **Batch = (size, slice)**: moves are ranked within their batch.
- **Improving (label) = the search's own stage-1 z ≤ −1** (z = (logr + off) / se, the driver's convention; the confirmation threshold). Secondary labels, report-only:
  z ≤ −2; "search-accepted" (decision accept / join / tentative); measured logr + off < 0.
- **Round-halves:** each round's moves are labelled separately on document halves A / B (even / odd position in the slice's document list; z_h = delta-method z on that half's common
  scored documents, `build358.py`). 4 rounds × 2 halves = 8 round-halves. The pooled full-sample reading (label z ≤ −1 on all documents, all rounds) is reported as the headline estimate.

## Priors (each gives a predicted change of log KL per move; rank ascending = most improving first; features / normalisation as w354 `fit354.py`: x = Σ_units [φ(K_cand) − φ(K_ref)] / (ref KL per scored row on the scored documents))
- (a) **M1 fitted prices:** NNLS ridge (λ = 10 at 2.50, the pick of #342) of the history pairs' y on the M1 features (second-order e-curve × family / depth / K-bin), **refit leaving out the
  move's round** (pairs of that round; for s195s also the s195c pairs) — `data/w358/in/fit-*-pairs.npz` (w354's pairs, unchanged).
- (b) **second-order prices alone:** Σ Δe2, unweighted (e2only).
- (c) **f2s:** Σ Δ f2s unweighted (Σ over a unit's keys of 2^f2s(key, K), w327's model); the LORO-weighted M4 version is reported next to it.
- (d) **naive:** numel·4^−K × family / depth weights = M6, LORO-fitted like (a) (λ = 100) — the comparison prior; the unweighted Σ Δ numel·4^−K (d0) is reported next to it.
- (e) **random order** (expected value computed exactly, 200 permutations for the order statistics).
- (f) **the search's own proposal order** (submission order within the batch).
- Extra, report-only: (g) the search's own predicted logr at submit (`pred_logr`, its kfit3 model); (h) the combined prior = rank-average of the unweighted b + c + d0; (h2) = rank-average of
  b + c + d0 + g.

## Metrics (per prior, within-batch rankings, pooled over batches)
- recall@p, p = 10 / 20 / 50 %: Σ_batches (improving moves among the top k_b = max(1, round(p n_b))) / Σ_batches improving; random's expectation uses the same k_b exactly.
- evaluations until the first improving move and until the median improving move (rank position, mean over batches with an improving move; also divided by n_b).
- gain curve: per batch, the move's gain g = max(0, −(logr + off)) for improving moves, cumulated in the prior's order; gain share after 20 % of the evaluations, and evaluations needed to
  reach 50 % / 80 % of the batch's total gain (Σ over batches, ratio to the search's own order = "evaluations saved"). **Independence assumption:** a move's measured outcome versus its
  ref is taken as fixed whatever else was evaluated before it; gains add (moves overlap in units and the incumbent moved during the run, so this is optimistic for global moves and ignores
  interaction); a prior only re-orders the proposals the search made (it does not generate better ones); evaluation cost counted as one per move (early-stopped moves cost less).
- CIs: 90 %, bootstrap over batches (2,000 resamples), paired for differences between priors.

## Rule (the brief's): a prior is **useful** if recall@20 % beats both (d) and (f) — difference CI lower bound > 0 against each — in ≥ 2 of the 8 round-halves (primary set P).
Per round-half the CI is the batch bootstrap of the difference within that round. Also reported: pooled P (all rounds), S, each kind group (local: pair / block / explore;
manual; global: partial / solve / thompson), size by size. Labels: pass (rule met and pooled difference CI lower bound > 0) / positive but unconfirmed (rule met, pooled not) /
inconclusive / null / negative. Caveat fixed in advance: the 2.50 price pass sits at the shipped (end-of-search) pick, so the prices see the end state of the search the history comes from.

## Amendment 1 (written AFTER the first results were seen; none of it changes the rule above)
- Round-halves: a round-half needs ≥ 3 batches and ≥ 1 improving move; s186 has only 2 batches (size × slice), so the rule is evaluated on **6 cells** (s173 / s190 / s195s × A / B), not 8.
- Added after seeing f2s lead the pooled recall (post-hoc, labelled so in every table): controls `j_nchanged` / `j_bytes` (bigger moves first; improving moves are more frequent among
  large moves, 17 % → 25 % from the smallest to the largest third, so a size artefact had to be excluded), size-tercile strata (rank within batch × third of Σ numel·|ΔK|), the
  within-batch Spearman of each prior vs the measured effect z·se, and the label noise ceiling (order by half A's z, read on half B's labels, and back).
- Random order is the mean over 200 permutations of the per-batch statistics (recall's expectation is exact).
