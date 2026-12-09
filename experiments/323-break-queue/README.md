# 323-break-queue — box2 break batch (w323, 12-09 → 12-11)

Brief `rad-local/workers/instr3/w323.md` (+ Amendments 1–3), report `rad-local/workers/out/w323.md`, pre-registration `PREREG.md` (committed before anything was queued).
Box2 dir `/data/q27/w323`: `queue.txt` (the job list; file order = priority), `queue/<TAG>.{done,fail}`, `logs/<TAG>.log`, `logs/sched.log` (watched), `runs/<arm>/`, `reads/<name>/eval-<set>.json`,
`mix/<size>/<arm>/` (item 1), `A2/` (item 9), `train-slots` (+ `train-slots.lowered`).

| file | what |
|---|---|
| `fam323.py` | FTR tags (family + layer) at any layer of the right type (checked against the config's `layer_types`), keys / regex for joint arms, shipped K by size |
| `qad323.py` | qad316 + `--bf16-layers` / `--bf16-exclude` (4c windows: frozen dense bf16 neighbours), `--seg-kl-cap`, `--worst-frac/--worst-weight` (item 6), `grad0.json` (Amendment 2) |
| `probe323.py` | one training arm (joint tags, any base level, seed, rows, window, extra flags); OOM → one retry at V 6 → `runs/NAME/OOM` (chain skipped) |
| `ev323.py` | the w316 read path on cxA / xcA / oodA (half A only), any level / size, dense-end (`--init`) and windowed reads |
| `requant323.py` | requant316 with fam323 / `--size` (re-encode one tensor at the shipped K + C9 / swj, swap into a level copy) |
| `quantmix323.py` | item 1: whole-trunk re-encode of a shipped mix (per-tensor K from map214), any settings file / seed offset |
| `swj323.sh` | one rxq.swjfit pass over listed sources (gate / up FTR arms, item 1 mixes) |
| `gradjob323.sh` | item 9: w308's A2 gradient pass on w308's uniform K3 / K2 levels |
| `sched323.py` | sched316 + `@skipif=PATH` + trainer slots from `train-slots` (4 while no w308 job runs, else 3; RAM guard: < 20 GB on 3 ticks → one fewer for good) |
| `mkjobs323.py` | the job list generator |
| `analyze323.py`, `robust_paired.py` | w316's analysis (HL / bootstrap / tail guard), not yet adapted to the pair / chain statistics in PREREG |

Run / regenerate: `./sync.sh; python3 mkjobs323.py | ./bput.sh /data/q27/w323/queue.txt` (the scheduler re-reads the file; done markers persist), then on box2 `bash /data/q27/w323/resume.sh`
(idempotent; `touch /data/q27/w323/STOP` = no new job starts). Status: `tail /data/q27/w323/logs/sched.log`, `ls /data/q27/w323/queue/*.fail`.
