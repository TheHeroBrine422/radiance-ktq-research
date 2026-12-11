# experiments/344-ftr-big-run: data + plan for the big long-context FTR run (w344, 12-10 / 12-11, INDEX #332)

Report: `rad-local/workers/out/w344.md` (lead's copy; headline = launch gate + plan). Nothing here trains: the launch is gated on w343's port (`/data/q27/w343/PORT_STATUS`) and the lead's card plan.

| step | script | where | output |
|---|---|---|---|
| 1 | `dl344.py OUT 10 20 30 85` | colo | WildChat-4.8M shards (revision of xgap-v1), multi-turn chats only |
| 2 | `select344.py chats344.jsonl` | colo | 640 chats (3-4 / 5-6 / 7-10 user turns = 35 / 30 / 35 %), first ≤ 10 user turns, 13-gram dedup (dd252 index + golden windows) on assistant and user windows; ~half flagged `s_arm` |
| 3F | `gen_f344.py chats344.jsonl OUT --workers 4` | VM, user's Qwen4 (iceman API, thinking off) | arm F: every assistant turn rewritten, each conditioned on the turns so far; a turn on the token limit cuts the chat |
| 3S | `run_s344.py chats344.jsonl OUT` (queue job `W344-GEN-S`) | box2, card pair, IQ6R-V4 server | arm S: the same for the `s_arm` chats with the project's 27B teacher sampler (T 0.7 / top-p 0.8 / top-k 20, not greedy) |
| 4 | `mkdocs344.py GENDIR POOLDIR` (`W344-DOCS`) | box2 CPU | chain232-layout documents (400k-token chunks), gen mask by genmask181 |
| 5 | `run_g344.py mt` (`W344-GOLD`) | box2, card pair (run338's recipe: blocking flock, chain232, TP2, bf16 KV, top-512) | `/data/q27/pools344/mt/golden` |
| 6 | `post344.sh` (`W344-POST`): `verify344.py mt`, `dedup344.py` | box2 CPU | `verify.json`, `plan/dedup-mt.json` |
| 7 | `dedup344.py plan/dedup-corpus.json calib=… xgap=… tset1=… tset2=…` | box2 CPU | audit of the existing training corpus against every judge (summary: `data/w344/dedup-corpus-summary.json`) |
| 8 | `mkplan344.py DIR --dedup plan/dedup-corpus.json,plan/dedup-mt.json` | box2 CPU | per-round + heal slices (`ids/`), plan231 specs / plans (`plans/`, plan246.py dry runs), ordered item lists (`items-*.json`), `report344.json`, the 64-doc monitor set |
| 9 | `sched344.py` | any | the sparse tensor schedule (8 rounds × 4 writers) |
| 10 | `ledger344.py REPO PLANDIR` | VM | ledger lines (`ftr344-train`, `ftr344-monitor`, `golden-f344mt`) |

Per-document ids of the plans (the user's traces are among the deep traces) stay on box2 (`/data/q27/w344/plan*/`); the repo holds counts only. Box2 layout: `/data/q27/w344/{in,code,gen/{f,s},mt,plan,logs}`, `/data/q27/pools344/mt/golden`. The VM's /workspace (virtiofs) intermittently fails with EMFILE: the F generator runs from `/var/tmp/w344`.

## After the golden (box2 `/data/q27/w344`, VM for the ledger)
1. `W344-GOLD` (queued after `W343-PORT3`; `STOP-g` is the stop file; the lead preempted it once: the chain resumes at the first unrecorded chunk) → `W344-POST` writes `/data/q27/pools344/mt/verify.json` and `plan/dedup-mt.json`.
2. `nice /data/q27/venv/bin/python -I code/mkplan344.py plan-final --dedup plan/dedup-corpus.json,plan/dedup-mt.json` (8 rounds × 2.5 M rows + heal 5 M; `--no-retired-judges` drops jc228 / j217 / jlong; `--dedup-th 0.3` the strict exclusion).
3. Copy `plan-final/ids/` and `plan/calib-tokens344.json` to the VM (`plan-final/`), then `python3 ledger344.py REPO plan-final` and commit the ledger / roles (path-specific).
4. Optional second pools (restartable, not released): `touch /data/q27/w344/S2.go` (264 more 27B-written chats → `W344-DOCS2` / `GOLD2` / `POST2` → golden `mt2`, needs its own source in mkplan) and more Qwen4 chats if iceman is back (`gen_f344.py` skips finished chats).
