# 306-alt-lr-probe — 27B free-tensor lr probe with judge reads during training (w306)

Brief `/workspace/rad-local/workers/instr3/w306.md`, report `/workspace/rad-local/workers/out/w306.md`. Box2 HIP cards 0 + 1, work dir `/data/q27/w306`.

| file | what |
|---|---|
| `qad306.py` | w298's `qad298.py` (one trunk tensor freed from its original weight) + `--judge-gold GOLDEN --judge-every ROWS --judge-parity P`: per-document KL sums of a judge golden read inside the trainer at row 0 (all docs), every N rows (docs with i % 2 == P) and at the end (all docs) -> `OUT/judge.jsonl` |
| `probe306.py` | one arm: free L44 down, train only that weight (`--train-tensors`), Adam at absolute weight lr, warmup 8 + cosine (`--decay-shape cosine-all`), clip-gnorm 3, w214 data plan or `--extra "--plan-ext ... --ext-root ..."` |
| `rq306.py`, `requant306.py` | production re-encode (= w298's requant298) of the final checkpoint's tensor + full j217 read of the re-encoded level |
| `curves306.py`, `rqpaired306.py` | judge-read curves (HL vs start, ratio of means, RoM w/o top-3, blow-ups; odd half = clean) and RQ / dense / BASE pairs |
| `fetch.sh`, `sync.sh`, `bput.sh`, `env306.sh` | copy results from box2 / ship the code / write a file there / job env |

Box2 scheduler (copy of w265's sched.py with w306 paths): `jobs.txt` = `TAG<TAB>command`, `queue/`, `logs/<tag>.log`; run `source env306.sh; setsid nohup $PY sched.py jobs.txt --cards 0,1 --forever > logs/sched.log 2>&1 < /dev/null &`.
Arm: `$PY .../probe306.py lr2e-5 --free-lr 2e-5 --rows 2e6 --card $CARD` (resumes from `runs/lr2e-5/state.pt`); re-encode: `$PY .../rq306.py lr2e-5 --card $CARD`.
Analysis: `python3 curves306.py ../../data/w306/runs ../../data/w306/curves --base <w298 base.eval.json>`; `python3 rqpaired306.py ../../data/w306/runs ../../data/w306/rqpaired.md --base <same>`.
