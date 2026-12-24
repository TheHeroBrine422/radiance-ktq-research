# 468: rules fixed before the first comparison of an estimate with KL (w481, 12-22 ~11:50 AM CT)

At this point no estimate has been computed. I have seen the stored KL reads (w446 / w453 / w460 / w464 tables). No constant is fitted to KL anywhere below.

## Data
Gradients and streams: `G` (129 calib documents, 131k tokens, 122k scored rows, category mix of the judge slices without tools) and `GT` (17 tool documents, 5.8k scored rows; noisy). Disjoint from K, K2, K3, L, AUD, TL, TA, U, U2, V1, V2.
KL labels: pooled KL change in % against the reference of the same slice, paired document bootstrap. Never read: U, U2, V1, V2, klH, held437, kl464B.

## Estimates
Notation: layer L run on the stored input of a POINT (bf16 model or the root student); e = its output minus the bf16 layer's output on the same input; g = stored gradient of the sampled-label NLL (2 draws); s(L,t) = g . e; N = scored rows.
| name | formula | point |
|---|---|---|
| **F-diag** | 1/2N sum_t sum_L s^2 | bf16 (a), root student (b) |
| **F-coh** | 1/2N sum_t (sum_L s)^2 (the brief's formula) | a, b |
| **F-win** | the same with s summed over windows of 64 positions first (errors of neighbouring positions add up at later rows) | a, b |
| **D1** | 1/N sum_t sum_L gK . (e(X) - e(root)), gK = exact KL gradient at the student | root student |
| **D2** | D1 + the F-coh form of e(X) - e(root) | root student |
| **R** | real KL with 1-4 layers or one family replaced in the root | - |
| baseline | 0.288 x change of E_in + 1.091 x change of E_out, family shares (w478); E_out alone; layer-local squared error (w459) | - |
Prediction in %: F: est(X) / est(reference) - 1. D: value / KL of the point on G.

**Primary (named now):** for changes that keep the codes: **D2**. For re-encodes: **F-coh (a)**. The others are reported beside them; if another one is better, that is a finding from the development set and has to hold on the test set.
What I expect: D2 passes on frozen codes. For a full re-encode D1 is about -200 % and its second order about +200 % (the two encodes' errors are nearly independent), so D cannot work there and F has to; F-coh carries the encode's luck, F-diag does not, so F-diag should have the smaller error against seed means unless coherent errors (gain shrinkage) are what matters.

## Bench
- **Development:** frozen codes: root-none, root-swj, w460's 20 dose reads, w448's 20 `e*-fz` (K + K2 + K3). Re-encodes: 4 dials at K 3, attn-g05-b2, rand-p0106, 12 loop candidates x seeds 1-3 (label = mean of the 4 seed reads), root, smoke-noop.
- **Test, nothing chosen on it:** w464's ~30 scored recipes (KL on L; tool documents on TL against GT), e0035's seeds and every w482 2B encode (predictions committed before their KL is read), then the 27B.
- **Reference:** frozen codes: root-swj. Re-encodes without swj: the mean of the root seeds' labels; the estimate's reference is the root seeds that exist as levels (root only until w482's seeds land).

## Pass
1. **Sign:** right on every change with |KL| >= 1 % and >= 3 standard errors, swj included.
2. **Nulls:** cluster p0120 / p0122 / p0102 / p0013 (p0205's lineage; KL 0.0 +- 0.2 %): mean prediction within +-0.4 %.
3. **Small changes** (|KL| 0.3-1.5 %, test set): root-mean-square error <= 0.6 x that of the E_in + E_out baseline and below that of "predict 0"; Spearman higher than the baseline's (document + candidate bootstrap, >= 95 %).
4. **Slope** of observed on predicted (through the origin, all changes up to |10 %|): interval inside 0.7-1.4. "No fitted constant" fails if 1 is outside the interval; it can still pass as a ranking.
5. **Resolution:** the standard error of the prediction (document bootstrap; for re-encodes also the spread over seeds of the same candidate) and the card-seconds per candidate are reported; useful = 2 sigma <= 0.5 %.
Verdicts are given separately for frozen codes and for re-encodes. A pass on one is not a pass on the other.

## Encode luck
Variance over the 3 seeds of the 12 candidates for each estimate, against the KL's own (0.456 % pooled per read). Which part (diagonal, coherent) follows the KL of the same encode is reported as a correlation within candidates.

## Partial real KL (R)
On the K slice (150 documents): third-of-depth and family replacements of p0120-s1, e0035-s1 and dial-gu-300 in the root; additivity = sum of the parts against the whole; noise = document bootstrap and spread over 3 seeds. Pass: the sum of parts within 2 sigma of the whole and fewer card-seconds than a full encode + read for the same resolution.

## Added 12-22 ~8:11 PM CT, after the development set, before the test set is opened
- **Named for the test set, frozen codes:** primary stays **D2**; second **D2win** (development: RMSE 0.62 against 0.86 %, 0.17 against 0.30 % on small changes). Any other column on the test set is descriptive.
- **Named for re-encodes (w482's encodes):** primary stays **F-coh (a)**; second **F-diag (a)** (development: rank correlation 0.94 / 0.89 on the loop candidates).
- The development set already misses pass mark 1 for D2 (gate exponent 3.0: +2.5 % observed, -1.4 % predicted) and mark 4 by a hair (slope interval 0.68-1.03). The marks do not change.
- `e0035-s1` was meant for the test set and stands in the development table of `cmp481.py` (one row, nothing chosen on it). It is not used as a test row any more.
- Pass mark 3 needs the E_in + E_out baseline and a document + candidate bootstrap for w464's recipes; `cmp481.py` has neither. Added in `test481.py`, written before the test set is opened.
- Reference on the test set: w464's own root (`x464-root`, the level the KL labels are against, and the expansion point). `cmp481.py` uses `root-swj` (another swj build, same settings); it is run unchanged as well.
- `base481.py` reproduces the stored E_in / E_out of the frozen levels to 1e-6, except box2's `root-swj` (0.2 % / 0.06 %, a different swj run than dad1's) and `e0061-fz` (0.9 % / 0.04 %).

## Added 12-22 ~8:19 PM CT: a second, fresh test for frozen codes, after the test set was read
**Why.** On the test set the named D2 has every sign right but fails mark 3, D2win nearly passes. Reading the formula again shows why: the errors of ALL positions of a document act together, so the second-order term is 1/2 E (sum over positions AND layers of g . de)^2 per document (**D2doc**). D2 squares each position alone, D2win each 64 positions; both drop cross terms. `agg481.py` had already computed the whole-document form; I had not named it.
On stored data (development and test, already read) D2doc has an RMSE of 0.16 % (development, 41 changes) and 0.32 % against the real KL of the same documents (16 changes). That is hindsight, so it needs new changes.
**Fresh set:** the 11 recipes of w464 with stored L reads that were not in the main run (r0047-r0052, r0055, r0059-r0061, r0064). I know their names only; neither their KL nor their content was looked at.
**Named:** primary **D2doc**, second D2win. No constant fitted. Marks: 1 (sign), 3 (small changes, plus the same comparison over all of them: RMSE <= 0.6 x baseline and below predict 0, rank correlation above the baseline's in >= 95 % of draws), 4 (slope interval, recipes and documents redrawn, inside 0.7-1.4), range |KL| <= 10 %, slice L. TL against GT beside it, not a mark (17 gradient documents).
If fewer than 4 of the 11 lie in 0.3-1.5 %, mark 3 on small changes is "not testable" there and the development set's small changes are quoted as hindsight.
Card: one hold of about 8 minutes, only the student point (store B).

## Result of the fresh test (12-22 ~10:20 PM CT), as it fell
**D2doc (primary) missed one pre-set mark: slope interval 0.77-1.81, allowed 0.7-1.4. D2win (second) passes the testable ones.** Mark 3 on small changes: not testable (0 of 11 between 0.3 and 1.5 %). r0047 and r0049 are the same scales byte for byte, so the 11 changes are 10. Tables: `data/fast-kl-468/out/fresh-2b-*.md`.

## 27B test, frozen codes (written 12-22 ~10:26 PM CT, before any estimate on the 27B; go from the lead)
**Named: D2win primary, D2doc second. This order was chosen after the 2B fresh test** (there D2doc failed on the noise of its 129 gradient documents). No constant fitted. One label draw (2B: two draws differ by 8 % of the second-order term).
- **Point:** w438's root at K 2.5 with today's swj (`scales/root`, equal to the level that was read). **Changes:** 14, same 400 trellises byte for byte (`lv27_481.py`).
- **Labels:** stored reads, pooled KL change against the root's read on the same documents, paired document bootstrap. **Text = klF's documents without tools / agentic (114).** Tool calls = the tool documents of klF + klT where both exist, reported apart, never in the verdict. Agentic (4 documents) is not judged.
- **Blind (only these count as confirmation):** `r0067` (its reads are queued, none has landed at the time of writing) and `r13g00` (unbias without a gate gain; no read; I do know that unbias on top of other gate settings lowered text KL and raised tool KL on this model). Their predictions are committed before I open their reads, with the state of the reads at that moment.
- **Not blind:** r0064, r13g05, r0013 (KL known to me), and w460's nine doses `root-swj-*`: an earlier session of w481 had w460's report with these numbers open.
- **r0002:** no 27B scales of it exist, so "byte for byte equal to w460's gate 1.0" cannot be shown. The level is used under its own name `root-swj-g100` with its own read.
- **Marks** as before: 1 sign at |KL| >= 1 % and 3 SE; 3 RMSE <= 0.6 x E_in + E_out's and below "no change", rank correlation above the baseline's in >= 95 % of draws (all 14, and those at 0.3-1.5 %); 4 slope interval with changes and documents redrawn inside 0.7-1.4. Computed on all 14 and on the non-blind 12; with two blind changes only sign and size can be judged there (within 2 combined SE).
- **Gradient documents:** calib documents whose ledger lines are only statistics, probe fits or 2B-loop slices; none from klF, klT, klQ, t27, kl464B or any judge / held / final slice; near-copies left out (`slice27b_481.py`). Eight text parts of ~45k tokens, each with klF's category shares, and 74 tool-call documents (64k tokens). Order P1, T1, P2, P3 ... until the card budget (2 card-h with the memory check) is used; every finished part counts, none is dropped.
- **Split halves:** documents by even / odd position; both halves' predictions and the correlation and RMSE between them are reported.
- **E_in + E_out on the 27B** needs held-out input rows of the 27B; if none exist in w438's store, the statistics version (H and H_out of the encoder) is used and named so.

**Fault found while choosing these documents:** 128 of the 129 general documents used for the 2B's gradients (G), and 79 of the 87 of the planned g27, belong to w464's kl464B (27B check slice). Its ledger use is named "kl464B" and `free481.py` only looked for names starting with a w-number. No KL of kl464B was read; on the 2B those documents gave gradients and a real-KL diagnosis, no choice of a recipe. g27 is discarded.
