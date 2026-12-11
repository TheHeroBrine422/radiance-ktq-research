# 343-ftr-long-context — long-context FTR on the finals trainer path (w343, INDEX #331)

Brief `rad-local/workers/instr3/w343.md`, report `rad-local/workers/out/w343.md`. Box2 root `/data/q27/w343` (code copy `code/`, `runs/`, `lv/`, `reads/`, `pair/`, `in/`).

| file | what |
|---|---|
| `qad343.py` | the trainer: qad326 (host-offload FTR) on qad220's w225 two-card split loop; gradient window = `--Q`; `--add-calib-docs`; `--spike-skip X`; seg-KL cap allowed in host mode (header) |
| `run343.py` | one job step: `train` (ftr / heal / ref), `requant` (requant323 refit off), `read` (qad323 --eval-only on F2-CX A / F2-XC A / LC-A [/ LD-A]; `--init` for healed scales) |
| `pair343.sh` | a two-card job in w323's one-card scheduler: a holder line keeps the second card's lock while the trainer line runs on both |
| `port343.sh` | the port's GPU checks on one pair: equivalence eq-ref (qad323, the finals loop) vs eq-new (qad343), then memory probes per window Q and depth |
| `eqcheck343.py` | the port verdict → `/data/q27/w343/PORT_STATUS` (+ `PORT_OK`), `port-check.json` |
| `plan343.py` | the data plan of a long arm on the CPU (steps, docs > 8k / 32k / 64k inside the row budget; `SEEDSCAN=1` = the order-seed scan) |
| `ana343.py` | paired per-document comparisons of read dirs (HL + 90 % CI, ratio of means, tail guards, mean log ratio) |
| `qedit343.sh` | edits of w323's `queue.txt` under its edit lock (`top FILE`, `after TAG FILE`, `del TAG`) |
| `sync343.sh` | push the code to box2 |
| `solo343.sh` | a one-card `@cpu` queue line: takes the first free card lock directly (`--card N` appended); waits while `pair/HOLD_SOLO` exists |
| `port343b.sh`, `port343c.sh`, `winv343.sh` | port checks: floor runs, window-invariance reads, per-group norm debug (`dbg343.py`), deep probes |
| `dbg343.py` | runs qad323 (ref) or qad343 (new) with per-Adam-group gradient norms logged before every optimizer step |
| `seg343.sh`, `diagrun343.sh`, `diag343.py`, `segsum343.py` | the 1,024-token segmentation check: per-row KL Q1k vs Q16k, layer / state diffs, 40-doc paired read, radiance `--kld-ref` on 42 docs |
| `pairs343.json` | the comparisons `ana343.py` reads (cap test, E4b) |

Two-card read: `run343.py read NAME --read-split` (through `pair343.sh`) = `qad343.py --eval-only sets ... --split-layers 32 --attn-gqa`: bitwise equal to the one-card
qad323 read (docs 464 / 511), for documents one card cannot hold (LD-A).

Pair / solo lines are `@cpu` lines with `W343_DIRECT=1` (they take card locks directly; the scheduler's card-0 worker was blocked by another worker's `@cpu`
job) plus an optional holder line (`pair343.sh hold NAME`, a normal GPU line) that hands its scheduler-owned card over; `pair/acquire.lock` serialises acquisition.

`../323-break-queue/requant323.py` gained `--config FILE` (refit off = w309's `iii_norefit/cfg.toml`); default unchanged.

## Rerun
```
./sync343.sh                                   # VM
# queue lines (box2 w323 queue.txt), e.g. the arm A16:
W343-T-A16    @slot=train @mem=45 @needs=/data/q27/w343/PORT_OK bash $C/pair343.sh run A16 $PY $C/run343.py train A16 --lr 1e-4 --spike-skip 5
W343-T-A16-H  @mem=1 @needs=/data/q27/w343/PORT_OK bash $C/pair343.sh hold A16
W343-R-A16    @mem=12 @needs=/data/q27/w343/runs/A16/ckpt-2e+06/.done $PY $C/run343.py requant A16 --card $CARD
W343-E-A16    @mem=35 @needs=/data/q27/w343/lv/A16/trunk/.done $PY $C/run343.py read A16 --level /data/q27/w343/lv/A16/trunk --card $CARD
```
Long-arm defaults: `--split-layers 32 --attn-gqa --state-card-gb 4 --cap 262144 --Q 16384 --V 1 --seed 1001 --add-calib-docs in/add-qad-long.json`
(69 calib qad-pool docs > 8k tokens, whole). Restart after a pair failure: remove `queue/W343-T-<arm>.done` and `-H.done`; the trainer resumes from `state.pt`.
