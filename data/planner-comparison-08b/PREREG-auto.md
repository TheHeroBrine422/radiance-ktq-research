# AUTO and AUTO-grad (w475 phase 2, INDEX #461): rules, written before the first counted run (12-23)

**Question.** Does the Opus sessions' method, as one tool without an LLM, reach their audit gain (Opus high one round -9.7 %, best run without token rows -10.0 %)? Does one backward pass replace the forward pass per direction?
**Same as phase 1:** Qwen3.5-0.8B, root = frozen K 2.5 codes + standard swj, FIT 400 documents, AUDIT 600. Only suh / svh / norm gains change. No token rows, no fit of free per-channel parameters to the head's output (the final norm gets two fixed directions like every other norm).

| arm | slopes | curvature | runs |
|---|---|---|---|
| AUTO (`fd`) | one forward pass per direction, 48 windows x 512 tokens | same passes, 32 sampled tokens a row | seeds 0, 1, 2 |
| AUTO-grad (`grad`) | one backward pass for all directions, 96 windows | 2 (coarse) / 4 (fine) more backward passes from sampled labels | seeds 0, 1, 2 |

- **Departure from the brief:** it asked for curvature from a few sampled *forwards*. A few forwards do not determine a 74 x 74 or 146 x 146 matrix; backward passes from sampled labels do, at the same kind of cost, and leave the solve unchanged. Four forwards per round only check slope and curvature; nothing is chosen from them.
- **Both arms:** `ktqar/wsp/auto.py`, defaults in `CFG`: 24 direction types + 2 for the final norm; round 1 = 3 depth zones, round 2 = 6 zones on other documents; ridge per type by document-wise cross-validation.
- **The scorer keeps 25 % of FIT (100 documents, by text type, another split for each seed) out of every fit.** They choose one of five settings a round (ridge x 1 or x 4, step 0.7 / 1 / 1.4, or no change). First 1,024 tokens of each.
- The direction types come from session O1a, which worked on the same FIT documents. So the *tool* is not blind to FIT; AUDIT is.
- Smoke (seed 99, coarse round only, FIT) came before these rules: AUTO -7.8 %, AUTO-grad -6.9 % on the held-back documents; the slopes of both agree (correlation 0.99). No setting was changed after it.
- **Mask:** fits, held-back score and curvature use the corrected mask (`gen.u8.model`). AUDIT is reported with both masks from one forward pass; the old one is compared with phase 1.
- **AUDIT:** each of the six levels once, after all six are finished, plus the root (needed for the corrected mask).

**Verdicts** (pooled KL vs root, old mask, mean over seeds):
- AUTO passes if the mean is about -9 % or better (<= -8.7 %) and every seed beats the gain regression G (-5.4 %, paired interval clear of 0). Between G and that: positive, but an LLM session still adds something.
- AUTO-grad replaces AUTO if its mean is within 0.5 points of AUTO's or better, at no more card time.
- Seeds vary the document split only: same codes, same root, one model.
**Stop** after AUDIT, or at 1.5 card-h for this turn. SEARCH and POLISH arms wait for the lead.
