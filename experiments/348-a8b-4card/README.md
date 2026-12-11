# 348-a8b-4card (w348, INDEX #336): A8b on 4 cards

A8b (w343 / w345: sp4 FTR on shipped 2.50, seed 1001, window 8k x 2 streams, cap 262,144 incl. the 245k calib trace, lr 1e-4, spike skip 5) OOM'd at
step 148 / 170 on the two-card naive split. This folder extends the split to 4 cards and finishes it.

| file | what |
|---|---|
| `qad348.py` | qad345 + `--split-cards N` (N >= 2; the naive split over N cards: layers in N equal blocks, qmodel.Student's own N-device placement; one process, one graph), spike-rule EMA replayed from `spike.jsonl` on resume, per-card memory log `mem348.jsonl` |
| `cmp348.py` | the equivalence check: two runs' `state.pt` leaf by leaf (bitwise or max diffs) + their train / spike log records |
| `job348.sh` | the 4-card job (one w323 queue line `W348-A8b4`): locks 0 -> 3, eq2 / eq4 (steps 121-122 from the step-120 state on 2 vs 4 cards; not bitwise -> controls eq2r / eq2c23 / eq4r and a hold for EQ_GO / EQ_STOP), probe at depth 245,760 window 8k, the resume to step 170, requant (refit off), probes window 12k / 16k, reads F2-CX A / F2-XC A / LC-A (card 0) + LD-A (split read, 2 cards) |
| `sync348.sh` | pushes the code to box2 `/data/q27/w348/code` |
| `queue-w348.txt` | the queue line (inserted before `W345-T-A8bR2`, which this job supersedes) |

`run345.py` (345-critic2) gained `--qad348`, `--split-cards N`, `--runs-dir`; CODE is now the script's own tree (same value for w345's copy).

Rerun: `bash sync348.sh`, then remove `/data/q27/w323/queue/W348-A8b4.{done,fail}` (every step is skipped by its output). Analysis: `ana343.py` with
w343's pairs (A8b reads land in `/data/q27/w343/reads/A8b`, `/data/q27/w343/reads/ld8-A8b`).

Results (w348 report `rad-local/workers/out/w348.md`; raw `data/w348/`): 4 cards = 2 cards bitwise on the repeat (eq4r vs eq2, `ana/eq-24r.json`; the
first 4-card process eq4 differed, `ana/eq.json`); probes at depth 245,760: 8k / 12k / 16k x 2 fit; A8b vs ctl8k negative, breaks chats (LC-A HL 2.90).
eq2s16 (split 16) and eq2r were started by hand on the job's held cards with the same run345 line (`--split 16` for eq2s16).
