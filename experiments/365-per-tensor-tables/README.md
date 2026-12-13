# #356 · w365 — per-tensor trellis tables on real 27B tensors (mad vs global Lloyd table vs per-tensor Lloyd refit)

Question (user 12-13, for QAD / healing): can the trellis table be per tensor — does fitting the 4,096-entry table to each real tensor beat one global table? Tensor-level only (CPU, no KL read).
**Stopped by the user 12-13 (codebook research closed): partial.** Full report: `rad-local/workers/out/w365.md`; numbers `data/w365/analysis_final.{txt,json}`.

## Code
| file | what |
|---|---|
| `tab365.py` | V = 1 table code on mad's hash: idx = ((s·0xd0474b + 0x2545f491) mod 2³²) >> 20 → int8 table[4096] × step (state-SD 1 for the global tables); LUT builders, weighted Lloyd refit, fixed-step int8 rounding, entry-change stats |
| `test_tab.py` | idx map and values equal `cs355x dump` of the same LUT program (checked K2.5 and K4 tables) |
| `make_global.py` | w359's `lut.b12.K{2,2.5,3,4}.L16.lut` → npz (q8, step) |
| `run365.py` | `rxq quant` on the CPU (w361's exact Viterbi, n = 1) with the table swapped in (`TAB_IN`; patches `deq.codebook_lut`, so encoder, C9 and decode read one table) and, with `TAB_OUT`, the refit from the tensor's own LDLQ encodes: entry = Σw·x / Σw, w = diag(L_ii L_iiᵀ) of the tile row's LDL block (captured from scaled_ldl's Cholesky); `TAB_FLOAT=1` = float-table bound arm (never run in full) |
| `pass365.sh`, `lane365.sh`, `mkjobs365.py`, `retab.py` | one restartable pass / the chain a → b → c1 → c2 (→ c3) per tensor / job list / rewrite of the first-version t1 tables with the fixed-step rounding |
| `analyze365.py` | per-tensor H_in- and H_out-diag-weighted decoded-weight error ratios (rowerr files), geomean + 90 % tensor bootstrap, family, table movement, open-loop in-sample SSE gain |

Colo: `/data/work/w365` (`src/`, `r1/<set>/<arm>/`, `tabs/`); sets k250s0 (19 tensors, shipped 2.50 K), k400s0 (10 tensors, shipped 4.00 K), k250s1 (second draw, seed offset 1). Run: `lane365.sh jobs365.txt r1 4` × 6 lanes, then `REF361=/data/work/w361/s1 analyze365.py r1 $HOUT out.json k250s0 k400s0 k250s1`.
