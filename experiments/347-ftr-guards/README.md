# 347-ftr-guards — high-lr FTR without blow-ups: guard ablation on the FV testbed (w347, INDEX #335)

Brief `rad-local/workers/instr3/w347.md`, report `rad-local/workers/out/w347.md`. Box2 root `/data/q27/w347` (code copy `code/`, `runs/`, `lv/`, `reads/`, `ana/`,
`in/`, `screens.log` = one line per trainer start / screen verdict / trainer end). Branch `exp/w347` (from `exp/w345`).

| file | what |
|---|---|
| `qad347.py` | qad345 + guards: `--trust-ratio` (G2), `--spike-rollback` (G5), `--no-clip-doc` (G6), `--huber-row-cap` (G3), `--doc-weight` (G4); logs `step347.jsonl`, `seg347.jsonl` |
| `run347.py` | run345 for w347 (OUT under /data/q27/w347, trainer qad347, step-50 screen + w344's step-25 abort, `screens.log`, `--dry`) |
| `test347.py` | CPU unit tests of the guard logic (fake host state; `python3 test347.py` on the VM) |
| `early347.py` | paired per-step train KL of two runs on the same plan (G1 decision; bitwise-prefix check) |
| `tau347.py` | G2's τ: Adam step ratio from a host-offload state.pt |
| `spikedocs347.py` | the documents of given steps of the FV plan (box2; output holds calib / tset ids: stays on box2) |
| `screen347.py` | per arm: monitor vs step 0, bitwise prefix vs FV, skips / rollbacks / caps, spike docs from seg347.jsonl |
| `bnoise347.py` | gradient noise scale B_simple (McCandlish 2018) from `qad347 --measure-only` runs (`meas347.jsonl`): document and 8k-window units, bootstrap CI over batches |
| `queue-w347-bn.txt` | the two measurement lines (V1.1 start, FV's step-40 state) + the analysis line, ahead of G2 |
| `pairs347.json` | full-read comparisons for `../343-ftr-long-context/ana343.py` (vs FVb, vs V1.1; LD-A) |
| `queue-w347.txt` | the W347 queue lines as inserted (before `W343-T-B8`) |
| `sync347.sh` | push the code to box2 `/data/q27/w347/code` |

## Rerun / analysis (box2)
```
experiments/347-ftr-guards/sync347.sh                                   # VM
cd /data/q27/w347 && cat screens.log
/data/q27/venv/bin/python -I code/experiments/347-ftr-guards/screen347.py /data/q27/w347/runs /data/q27/w345/runs/FV G2 G5 G6 G7 G3 G4 --json ana/screens.json
/data/q27/venv/bin/python -I code/experiments/343-ftr-long-context/ana343.py code/experiments/347-ftr-guards/pairs347.json --out ana/full347.json
/data/q27/venv/bin/python -I code/experiments/347-ftr-guards/bnoise347.py v11=runs/BN-v11 FV40=runs/BN-FV40 --json ana/bnoise.json
# a trainer that crashed: its pair343 line is marked done (pair343 exits 0); re-queue with rm /data/q27/w323/queue/W347-T-<G>.done /data/q27/w343/pair/W347<G>.rc (it resumes from state.pt)
```
