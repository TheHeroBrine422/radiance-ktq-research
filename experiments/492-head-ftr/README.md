# #492 head-only FTR: train the 27B's LM head on the frozen 2.50 trunk's final states (w507, 12-23 / 12-24)

**Verdict (lead, 12-24):** positive but tiny: best -0.11 % [-0.15, -0.06] typical document on the curve set (Adam 1e-6, 0.3M rows), chosen
as the best of 15 s4 arms; the second slice was not read (lead's decision, after its capture ran out of card memory), so it is unconfirmed by
`RULE-s4.md`. Not worth it at 0.3M rows for the 2.50 27B. Untested: 1M / 3M rows, other trunks (K 2.0), other correction forms (low rank,
5,120 x 5,120 correction), a training mix matched to the judge mix.

## Files
| file | what |
|---|---|
| `ftr507.py` | trainer: full head (f32 master) or per-token gain + bias; Adam or SGD preconditioned by (H + 0.01 mean-diag I)^-1; exact KL to the bf16 teacher from stored teacher states (top-512 fallback); shrinkage toward the original head in pseudo-rows; EMA weights; curves, per-row KL / top-1 at full reads, RULE-s4 check |
| `data507.py` | row sets: w476's stored states, w507's cache; masks `gen.u8.model` (default) / `@old` |
| `check507.py`, `diag507.py`, `ofls507.py`, `val507.py`, `val2_507.py` | step 1.1 / 1.2, top-512 vs exact diagnosis, closed-form overfit floor, cache vs reader, int8-activation check |
| `select507.py`, `allow507.py`, `select507.json`, `allow-w476fit.json` | document selection and exclusions (late judge / check / final uses, w476 bad set, w506 packs, near-copies) |
| `cap507.py`, `capT507.py` | student (2.50 trunk) and teacher (bf16, HF) final-state capture |
| `report507.py`, `plot507.py`, `gridplot507.py`, `read2_507.py` | pooled + HL reports, plots, second-slice read (not run) |
| `cfg/`, `runs/` | every arm's config and raw curves / steps / per-document and per-row KL; `report-s3.json`, `report-s4.json`, `tails-s4-curve.json`, plots `*.png` |
| `RULE-s4.md`, `slice2-s4.json` | decision rule (committed before s4) and its second slice (never read; released) |
| `ledger-lines-507.jsonl` | ledger lines (calib ones also in `corpora/pools/ledger.jsonl`) |

## Rerun (box2, through labq)
Copy this folder to `/hero/q27/w507/code`; `select507.json` there; capture `python cap507.py /data/q27/w214/lv/2.50 select507.json cache curve s0`,
`python capT507.py select507.json cache curve s0` (needs <= ~25k-token documents per card; a 32k document ran out of memory); one arm
`bash run507.sh ARM` (cfg/ARM.json -> runs/ARM). CPU check: `python dry507.py /tmp/dry`. The caches and end weights were deleted on 12-24.
