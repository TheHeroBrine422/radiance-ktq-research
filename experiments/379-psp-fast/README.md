# 379 · w390 — make psp fast (corridor psp)

psp (CV-C1: LDLQ's tile search under the tile's 16 × 16 block of the input Hessian, #288 / #304) gains ~3.4 % H_in-weighted decode
error at zero decode cost, but its per-survivor search was ~40× the plain search's encode time. This experiment: why, what does not
work, and a search that keeps the gain at ~1/11 of psp's search time (**corridor psp**: `Options::psp_mode = 2`, tool `--psp-mode 2`,
recipe `psp=fast`, in keptn's private ktquant; branch `wip/w390-psp-fast`, not pushed; never copied here). Report:
`rad-local/workers/out/w390.md`. Only our simulator, scripts and numbers live here.

| file | what |
|---|---|
| `psim.cpp` | host simulator (f32) of the tile search under a block metric on real LDLQ tiles: plain, exact psp, and the variants tried (see `--variants` in `main`): plain start + one pass (`psp_p0plain`, `_r` = + rolled second pass), weighted diagonal, shared feedback, reduced-state (`redM`), M-algorithm (`beamM`), corridor by top-M through-cost (`corM`), by threshold (`thrD`, `thrDcCAP`), hashed slots (`hthrD_M`), one nominee a bucket (`bktM_S`), the kernel's level rule on fp16 costs (`levM`, `levrM` 2 rounds, `levtM` 3 rounds, `levxM` linearised round-2 corridor, `levwM_W` seam window), low-rank metrics (`rankR`); `synthA` = synthetic tiles with random dense metrics. `g++ -O3 -march=native -fopenmp psim.cpp -o psim; psim PREFIX K --tiles N --skip S --variants a,b,..` |
| `eval390.sh` | dad1: `exl3v3_tool tensor` on bench tensors (two-sided production args, ktquant's own sign draws), env / flags passed through |
| `q1.sh`, `q2.sh`, `q3.sh` | the bench runs: quality (no warm-up) for plain / exact psp / corridor variants; timing (warm) for plain and the corridor; K 2 / 3.375 / 4 on three tensors; 3 rounds |
| `ana390.py DATA` | tables from the copied tool outputs (`data/w390/runs/LABEL/TAG/tool.kK.{jsonl,err}`) -> `data/w390/tables.md` |

Data: `data/w390/` (`bench-set.json` = w380's 13 tensors, `runs/`, `tables.md`, `logs/` = card selftests and the per-kernel timing run `x1.log`).
Tile / metric dumps for the simulator came from ktquant commit `26f09f8` (env `LQ_PSPDUMPX`, `LQ_PSPDUMPV`; removed at the branch tip);
they stay on dad1 (`/data/w390/xdump`, 7 tensors) and colo (`/data/work/w390/xdump`), simulator outputs on colo (`/data/work/w390/sim*.jsonl`).

## Result (RX 9070 XT, 13 bench tensors at the shipped K, two-sided; `data/w390/tables.md`)

| | H_in proxy vs exact psp (geo, 90 % tensor-bootstrap CI) | proxy_2s vs exact psp | psp's gain kept (min / mean over tensors) | tool quantize time vs plain (geo; range) | LDLQ search time vs plain | vs exact psp's search |
|---|---|---|---|---|---|---|
| exact psp (`psp=on`) | 1 (psp / plain 0.9667 [0.9515, 0.9793], 13 / 13) | 1 (0.9694) | 1 | ×45.4 (×13–94) | ×80 | 1 |
| **corridor, 512 members, 2 rounds** (`--psp-mode 2`) | **0.9993 [0.9990, 0.9995]**, 11 / 13 below 1, max 1.0006 | **0.9990 [0.9989, 0.9991]**, 13 / 13 | 0.993 / 1.106 | **×4.45 (×1.97–7.25)** | ×7.09 | **÷11.2** |
| corridor, 512, 3 rounds | 0.9982 [0.9980, 0.9984], 13 / 13 | 0.9981 | 1.005 / 1.159 | not timed (~×1.5 the 2-round search) | | |
| corridor, 256 members, 2 rounds | 0.9998 [0.9992, 1.0004], 10 / 13, max 1.0033 | 0.9995 | 0.972 / 1.096 | search −13 % (2 tensors, `x1.log`) | | |
| corridor, 512, 1 round | 1.0054 [1.0039, 1.0069], 0 / 13 | 1.0050 | 0.715 / 0.807 | not timed (~half the 2-round search) | | |
| plain start + one per-survivor pass (`--psp-mode 1`) | 1.0055 (2 tensors) | 1.0057 | 0.907 / 0.932 | ~half of exact psp | | |

Other rates (L3k, L39o, L10z at K 2 / 3.375 / 4): corridor / exact psp H_in proxy 0.9980–0.9997 (all below 1); corridor quantize time
÷13–16 (K 2), ÷5.5–7 (K 3.375), ÷3.2–5.2 (K 4) of exact psp's, ×2.7–7.2 of plain's.
Target of the brief (≤ 3× plain at ≥ 95 % of the gain): the gain is kept in full; the time is ×4.45 (geo) of plain's quantize time, not ≤ 3×.

## Tile-level findings (simulator, real tiles from psp LDLQ runs; share of exact psp's gain kept)

Dead: iterated plain searches with shifted targets (majorise-minimise / Jacobi; GPU harness at ktquant `68cb80d`: 0.3 %), weighted diagonal
(< 0), one shared feedback (−51 %), reduced-state psp (4,096 buckets 63 %, 1,024 < 0), fixed-threshold corridor with a node-order cap (0 %),
hashed slots (80–95 %), one nominee a bucket (0–17 %), a seam window instead of the full second round (64 / 128 / 192 of 256 steps:
76–98 / 87–98 / 99.5–100 %), a path-linearised corridor for round 2 (worse than the plain one). Works: M-algorithm on psp's own costs with
4,096 survivors (97 %; needs a per-step selection over all nodes), rank-1 metric (88 %: the blocks are ≈ diagonal + one direction),
**top-M corridor from plain forward + backward costs: 256 / 512 / 1,024 members = 94 / 97 / 97 % with one round (the one-round ceiling,
plain start + full psp pass, is 71–98 %), 98–117 % with the rolled second round**. Under dense random metrics (synthetic, psp gain 36 %,
far stronger than any real block) 512 members keep 77 %, 2,048 keep 89 %; at psp gain 11 % (synthetic) 95 % / 99 %.
