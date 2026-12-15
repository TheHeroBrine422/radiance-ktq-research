# 369 — HEPH on DS4.1-F-1214's MXFP4 routed experts (w379)

Report (local): `rad-local/workers/out/w379.md`. Raw phase-1 results: `data/heph369/grid/<mat>-L<layer>-e<expert>.jsonl` (one line per K),
tables `data/heph369/tables-grid.md` (agg.py output).

| file | what |
|---|---|
| `heph.c`, `heph.py`, `test_heph.py` | #226's HEPH Viterbi + MagStrat codebook, plus (w379) the Kt = 4 MagStrat extension (K in (3, 4]: two complementary-sign magnitude permutations per history) and the free-boundary pass cost output (`free_cost`, for the tail-biting gap) |
| `grid_fit.py` | phase 1: plain HEPH, h = 1, on one 1214 expert matrix (w1 / w3 / w2, all rows) at W379_KS; exact share, miss distance / sign flips / miss rate by magnitude, rel_z, rel_w, bpw, tail-biting gap, encode time |
| `sample.py` | the seeded sample (seed 379): one layer per 5-layer band (3, 6, 12, 17, 22, 28, 31, 35), 6 experts each, 3 matrices = 144 matrices |
| `run_grid.sh` | restartable xargs driver (box2 CPU, single-thread jobs, nice 10) |
| `agg.py` | markdown tables (bootstrap CI over experts) |

## Rerun (box2, CPU only)
```
# checkpoint: /hero/q27/ds41-1214/model (DS4.1-F-1214, copied from the pipeline host); code: this dir -> /data/q27/w379/code/heph379
cd /data/q27/w379/code/heph379 && gcc -O3 -march=native -fopenmp -shared -fPIC heph.c -o libheph.so && python3 -I test_heph.py
cd /data/q27/w379 && bash code/heph379/run_grid.sh 16 grid           # 144 matrices x K 2 / 2.5 / 3 / 3.5, ~6.3 core-h
python3 -I agg.py ../../data/heph369/grid > ../../data/heph369/tables-grid.md
```
Deterministic: codebook seed 1, the Viterbi has no randomness.
