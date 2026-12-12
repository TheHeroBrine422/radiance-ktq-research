# 357-joint-ftr — joint FTR restart: trainer, B_noise, LR grid, early benchmark (w357, INDEX #345)

Brief `rad-local/workers/instr3/w357.md`; report `rad-local/workers/out/w357.md`; rules **`RULES.md`** (pre-registered; copy on box2 `/data/q27/w357/RULES.md`).
Branch `exp/w357` from `exp/w356` (w356's plan). Box2 root `/data/q27/w357`: `code/`, `plan/`, `mon/`, `runs/`, `lv/`, `reads/`, `chk/`, `sel/`, `fin/`, `ana/`,
`events.log` (one line per start / end / verdict; US Central).

| file | what |
|---|---|
| `qad357.py` | trainer = qad351 + `--scales-lr` (the scales' own V1.1-heal schedule), `--clip-doc-scope weights`, `--measure-only` with trainable scales (B_noise of scales exact + weights sketched, raw and Adam metric, `--bn-adam-from`), plan231 + R-rot streams (and heal arms on the streams) |
| `run357.py` | one queue step: `train NAME [--screen]` / `requant NAME` / `read NAME --level DIR`; every run's spec from its name (`spec()`) |
| `chk357.py` | §0 checks on one pair: CHK-REF ×2, CHK-NEW, CHK-WO, CHK-DEPTH, then the comparison → `chk/CHK.json`, `chk/CHK_OK` |
| `bnoise357.py` | §1 B_noise (w350's estimator on scales / weights / combined × raw / Adam) + the rule → `ana/bn357.json`, `GO_GRID` |
| `ana357.py` | `screen` (step-50 rule → `sel/`), `final` (best cell → `best.json`), `bench` (best vs HEAL), `table` |
| `mkmon357.py` | the 40-doc chat monitor (w351's 50 minus the 10 the plans train) |
| `mkq357.py` → `queue-w357.txt` | every W357 queue line (appended to w323's queue) |
| `test357.py` | CPU tests (schedule = qad220 WSD, Adam metric, bnoise357 on synthetic data with known B, screen rule, queue) |
| `sync357.sh` | VM → box2 code copy (+ `code/READY`) |

## Rerun
```
python3 test357.py                                       # VM, CPU (~5 min)
./sync357.sh
# box2 (CPU): plans (done 12-12)
python -I /data/q27/w345/code/experiments/345-critic2/mkplan345.py /data/q27/w357/plan --rounds 1 --round-rows 2000000 --heal-rows 2000000 --V 8 --Q 8192 --ranks 1 \
  --heal-deep xg1 --dedup /data/q27/w344/plan/dedup-corpus.json,/data/q27/w344/plan/dedup-mt.json
#   then spec-heal.json with "seed" 1000 / 1001 -> plan246.py -> plan/plans/plan-heal-s1000.json / -s1001.json
python -I code/experiments/357-joint-ftr/mkmon357.py
$PY code/experiments/357-joint-ftr/run357.py train JMM --dry     # parse any run's trainer command
# queue: python3 mkq357.py > queue-w357.txt; append on box2 under flock /data/q27/w323/queue.edit.lock
```
Restart: a failed line → `rm /data/q27/w323/queue/W357-<TAG>.fail` (trainers resume from state.pt; the measurement BN restarts fresh, the old attempt is
moved to `runs/BN.partK`). Stop one trainer: `touch /data/q27/w357/runs/<NAME>/STOP` (saves; the line's retry resumes).
