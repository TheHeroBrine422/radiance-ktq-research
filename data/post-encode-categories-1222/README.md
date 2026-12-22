# Post-encode recipes by text category (lead, 12-22; from w464's and w460's stored per-document reads, INDEX #450)

KL change vs the root with today's swj, %, pooled per category, 90 % document bootstrap. Selection slices, many recipes read on them. The scripts read `/var/tmp/ktqar-pe/reads*` and a doc -> category list made from calib.jsonl.

**27B K 2.5 (klF + klT, 218 documents, no overlap)**

| | docs | rows | un-shrink + gate 0.5 | gate 0.5 alone | un-shrink + gate 1.5 |
|---|---|---|---|---|---|
| prose, chat, math, code, multilingual | 114 | 118,183 | -2.34 [-2.79, -1.89] | -1.02 [-1.31, -0.74] | -0.81 [-1.50, -0.10] |
| agentic (swe-smith 3, openhands 1) | 4 | 23,218 | -4.61 [-6.35, -2.19] | +1.13 [-0.23, +2.57] | -0.68 [-3.69, +1.53] |
| tool calls | 100 | 17,374 | **+4.95 [+2.59, +7.10]** | +1.08 [-0.22, +2.31] | +8.79 [+4.94, +12.67] |
| - glaive-fc-v2 | 54 | 7,290 | +8.43 [+5.57, +11.37] | +2.07 [+0.30, +3.60] | +12.46 |
| - hermes-fc | 24 | 9,464 | -0.57 [-4.59, +3.92] | +0.25 [-1.75, +2.43] | +3.59 |
| - when2call | 22 | 620 | +0.96 [-2.81, +4.61] | -1.81 [-5.05, +1.64] | +3.13 |

klT's pooled +0.19 % for un-shrink + gate 0.5 mixed 4 agentic documents (60 % of its rows, better) with 84 tool-call documents (worse).

**2B K 2.5 (L + AUD + TL + TA)**, un-shrink + gate 1.5: tool calls (195 docs) +7.04 [+5.77, +8.30]; every other category with >= 8 documents better, code -2.2 to multilingual -8.3. Agentic: only 3 documents / 576 rows.
