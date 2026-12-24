# One jump on the 27B (w498, #468): map, prediction and rule, 12-23 ~2:58 PM CT, before any read of this map or of DW on these documents

**Question:** do the price passes of step A, already paid for, give a clearly better map than w480's DW at the same size? One map, one read, no second try on these documents.

## The map: `map27.json`, rates sha256 `a7222ea43b13988c567cd5d85dbe0d3e354c34cce2f17152f3d4471cafa6e606` (`map27.py`)
Mean K 2.5 (DW's exact bytes), quarter steps 2-4, the store's codes. Built from fit data only: the two passes (uniform, DW) and w480's 58 mix reads on the same probe texts.
- **Start:** each unit's damage = mean of the two passes' shares, smoothed as in the loop.
- **Unit-kind misses are used,** not by hand: 24 band factors shrunk towards 1 (sd 0.15), fitted on the 58 mixes' typical document. Result: gate + up in the last quarter 0.90, `down` in layers 16-31 1.23.
- **The size miss is used as a fixed cost of change:** every mix is about 2.8 % worse than its prices say. It enters the choice as 2.8 % x the share of weights whose rate leaves DW's. So the map changes a rate only where the gain pays for that.
- **Why this form** (leave-one-out over the 58 reads): error 1.04 % with cost and factors, 1.88 % without the cost, 1.24 % when the start is weight counts instead of the passes. The shrinkage was picked there too. That the cost scales with the weights moved is an assumption; it brings DW over uniform on w480's old slice dj from -15.2 to -12.9 % (read: -12.3 %) but does not explain S over DW (predicted +4.0 %, read -0.5 %).
- 33 % of the weights change their rate. Up: attention k / v in the last half, GDN out in the first quarter. Down: attention in the first half, GDN qkv in layers 16-31.

## Prediction, typical text document against DW
| | without the fixed cost | with it |
|---|---|---|
| in sample | -3.6 % | -2.7 % |
| chosen on half the fit documents, priced on the other half (16 splits) | -2.4 % (sd 0.4) | -1.4 % (sd 0.7) |

**I expect about -2 %, so more likely below the 3 % mark than above it** (my guess: 1 in 6 to pass). No prediction for tools: the prices saw no tool or agent turn.

## Documents
- **Decides: dx,** 600 texts (654,060 tokens), drawn by w480 for judging DW / DW2 / S. No map was fitted on them, none has been read there. w480 will still read its three maps there; that is a separate question.
- **Apart: `own-tools-judge1`** (49; read once on the 27B by w506) **and `own-agent-judge1`** up to 8,192 tokens (27 turns, unread). Only if they fit in the card limit.
- Ledger lines first (676, use `w498-jump27`).

## Read
Both maps one after the other on one card, w480's reader, settings, container recipe and codes (`jump27.py`), in own containers, each weight checked against the store. Corrected mask. Limit 0.4 card-h (1,440 s).

## Rule
1. **Typical document (HL, `tools/eval/typical.py`) with its 95 % interval, jump against DW on dx, decides.**
   - **3 % better or more and interval below 0:** the full loop is worth proposing.
   - **Interval covers 0, or less than 3 % better, or worse:** no loop on the 27B for now.
2. **Tools:** `own-tools` or `own-agent` above 1.05 (typical document) with the lower end above 1 blocks the map, each pack by itself.
3. **Beside it:** pooled ratio, top-1 agreement in points, 99th and 99.9th percentile of the per-token KL, excess mass. A percentile whose interval lies above 0 blocks adopting the map until it is understood; it does not change rule 1.
4. **One encode a map.** About 2 % of encode luck is not in any interval, so even a pass is "unconfirmed" and a miss is not proof that no better map exists.
