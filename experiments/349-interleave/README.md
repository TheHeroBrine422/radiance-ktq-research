# 349-interleave — document interleaving in the FTR trainer (w349, INDEX #337)

Brief `rad-local/workers/instr3/w349.md`, report `rad-local/workers/out/w349.md`. Box2 root `/data/q27/w349` (code copy `code/`, `runs/`, `lv/`, `reads/`, `ana/`,
`events.log` = one line per trainer start / end, the EQ verdict and each arm's verdict).

| file | what |
|---|---|
| `qad349.py` | trainer = qad347 (all guards off) + `--streams-in-flight N`, `--windows-per-step K`, `--rotate`, `--park-host-gb`, `--mem-floor-gb`, `--monitor2` (report-only LC-A 4k monitor), `--gdn-detach-every C` / `--attn-detach-every C` (gradient cuts inside a window, forward unchanged) |
| `run349.py` | one job step (train / requant / read) with P12's defaults; OUT under `/data/q27/w349` |
| `plan349.py` | CPU plan of an arm to the row budget: positions / docs per step, reserved host bytes, guard waits (`data/w349/plans.txt`) |
| `test349.py` | CPU tests of `rotate_plan` (windows kept in order, K different streams, rotation, identity at V 1, host guard) |
| `test349b.py` | box2 CPU tests of the GDN / attention gradient cuts (forward equal, cut gradients exactly 0) |
| `step1chk349.py` | a cut arm's step-1 forward vs P12's (events.log line) |
| `eq349.py` | flags-off check: runs/EQ (P12's command + `--max-steps 3`) vs P12 bitwise |
| `ana349.py` | the pre-registered verdicts (ana343 on `pairs349.json` + turn343 slopes) |
| `queue-w349.txt` | all w323 queue lines as inserted (first batch after `W347-T-G4`; `queue-w349b.txt` = the lead follow-ups) |
| `sync349.sh` | push the code to box2 |

## Rerun
```
python3 test349.py                                   # VM, CPU
./sync349.sh                                         # VM -> box2
# box2: plans
/data/q27/venv/bin/python -I plan349.py --V 8 --K 4  # R-wide's plan
# queue: bash /data/q27/w343/code/experiments/343-ftr-long-context/qedit343.sh after W347-T-G4 /data/q27/w349/queue-w349.txt
# after the reads: /data/q27/venv/bin/python -I ana349.py
```
Restart a failed trainer: remove `/data/q27/w323/queue/W349-T-<arm>.done` and `/data/q27/w343/pair/W349<arm>.rc` (it resumes from state.pt; the open
streams' states are rebuilt from their prefixes, so a resumed run is rounding-level, not bitwise, vs an uninterrupted one).

Notes: `--alloc-conf expandable_segments:True` fails at the model build on box2's ROCm (OOM with 24 GiB free): do not use it. requant323 symlinks the level-in's
`.done`; run349 unlinks it before writing its own (run343 / run347 still write through it into the shipped level's marker).
