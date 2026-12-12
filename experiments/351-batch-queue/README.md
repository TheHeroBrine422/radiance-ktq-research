# 351-batch-queue — multi-day FTR batch queue, "break batch 2" (w351, INDEX #339)

- Brief: `rad-local/workers/instr3/w351.md`. Report: `rad-local/workers/out/w351.md`.
- Pre-registered rules: **`RULES.md`**, copied to box2 `/data/q27/w351/RULES.md`.
- Box2 root `/data/q27/w351`:
  - `code/` = this worktree's code;
  - `runs/`, `lv/`, `reads/`, `ana/`, `mon/`, `lcs/`;
  - `events.log` = one verdict line per stage; the lead's watchdog wakes on it.
- The queue lives in w323's `queue.txt`, run by `sched323.py` (lines `W351-*`, appended at the end, 151 lines). No new scheduler; nothing holds cards
  outside it. Trainers use `pair343.sh` (one card pair); reads / re-encodes use `solo343.sh` (one card).

## Files
| file | what |
|---|---|
| `RULES.md` | every decision rule, written before any result (Amendment 1: 2.84M rows = one epoch, lead) |
| `prune351.py` | stage 0: comments out w323's GO_W323-gated backlog (`#w351-pruned `), keeps the `s1-*` / `s2-*` seed-spread arms, drops `W349-*-P12attn1k`, un-gates `W349-T-Rwide8b` from P12attn1k |
| `selmon351.py` | stage 2: picks the 50 chat-monitor docs → `mon/chatmon.json` (+ manifest; repo copy `corpora/pools/chatmon-1212/`) |
| `qad351.py` | trainer = qad349 + `--monitor-chat` (chatmon, scored every fixed eval) + the abort rule (`ABORT351.json` + `STOP`) |
| `run351.py` | one queue step: `train CELL` / `requant CELL --ck CK` / `read NAME --level DIR`. Cell spec from its name (`spec()`); `END351.json` only when the run really ended |
| `plan351.py` | the batch axis (K list) from w350's B_noise → `plan.json` (decide() = RULES.md stage 3) |
| `ana351.py` | monitor curves, paired reads (ana343), turn slopes (turn343), frontier, events lines; `--seedpick` / `--best` / `--lcs` |
| `lcs351.py` | stage 4 self-written LC panel: bf16 regeneration (radiance TP2 server) → docs → chain232 golden → halves |
| `plancheck351.py` | CPU: a cell's data plan exactly as its trainer builds it (steps per K: `data/w351/plans.txt`) |
| `mkq351.py` → `queue-w351.txt` | every W351 queue line |
| `test351.py` | CPU tests (decide, abort_check, lr axis); `anatest351.sh` = box2 end-to-end test of ana351 on w349's real reads (writes /tmp only) |
| `sync351.sh` | VM → box2 `/data/q27/w351/code` (+ `code/READY`, the queue's gate) |

## Cells and the chain of gates
| cells | gate (`@needs`) | spec |
|---|---|---|
| B1L / B1M / B1H | `code/READY`, `mon/chatmon.json`, w350 shipped started (`w350/runs/shipped/run350.json`), w349 Rwide8b started (`W349Rwide8b.partner`) | K 1, lr 1.25e-5 / 2.5e-5 / 5e-5 |
| `W351-PLAN-shipped` / `-v11` | shipped B json (or the three B1 cells ended + the V1.1 json) + `W349-T-Rwide8b.done` | → `plan.json` (K list) |
| B2* / B3* | `plan.json` | K = plan's 2nd / 3rd, lr = 2.5e-5 √K × {0.5, 1, 2} |
| `W351-SEEDPICK` | all 9 grid `END351.json` | → `seedpick.json` → S1 / S2 (order seed 1001) |
| `W351-BEST` | all 9 grid `ana/CELL.final` | → `best.json` → G4, V11h, V11x1, `W351-LCS`, LCS-A reads |

Per cell: `W351-T-C` → `R` / `E` / `ROWS` / `ANA` at `raw-1.4e+06` and at `2.84e+06` (the end lines `@skipif` the cell's `ABORT351.json`) → `CLN-C`
(deletes `state.pt`; checkpoints stay).

## Restart / edit
- **Stop the queue politely:** `touch /data/q27/w323/STOP`. This stops all of w323's scheduler.
- **Stop one trainer:** `touch /data/q27/w351/runs/C/STOP`. It saves and exits; the line fails its `test -e END351.json`, so the scheduler retries it, and
  run351 renames a non-abort STOP and resumes. To stop it for good, also comment out the line.
- **Edit lines:** do it under `flock /data/q27/w323/queue.edit.lock`. Regenerate: `python3 mkq351.py > queue-w351.txt`, sync, then on box2 replace every
  `^W351-` line (see report §Queue).
- **Restart a failed step:** `rm /data/q27/w323/queue/W351-<TAG>.fail` (trainers resume from `state.pt`; requant / reads skip finished parts).
  - For a pair job, also `rm /data/q27/w343/pair/W351<C>.rc`. That is optional: pair343 ignores it on `run`.
- **If w349's Rwide8b never starts or is removed:** the B1 cells and the plan wait for it. Drop `W349Rwide8b.partner` from the B1 lines' `@needs` and
  `W349-T-Rwide8b.done` from the PLAN lines; K_max is then 4.
- **Code change:** edit here → `./sync351.sh`. Running trainers keep their loaded code; a spec change of a started cell fails its assert by design.

## Rerun the checks
```
python3 test351.py                                                    # VM
./sync351.sh
# box2: bash /data/q27/w351/code/experiments/351-batch-queue/anatest351.sh   (~5 min, /tmp only)
# box2: run351.py train X --dry --spec-json S.json | head -1 | plancheck351.py OUT   (CPU plan of any K)
```
