# 316-ftr-family — free-then-requant (FTR) family screen on Qwen3.8-27B (w316)

Brief `rad-local/workers/instr3/w316.md`, report `rad-local/workers/out/w316.md`, pre-registration `PREREG.md` (written before any read of the fresh pools). Box2 work dir `/data/q27/w316`; code deployed by `sync.sh`.
One tensor per family x two depths of the shipped 2.50 mix (`fam316.py list`): free it (bf16 master from the original weight, scales gone, every other tensor at its shipped codes), train 2.0 M gen rows
(w306's recipe: lr 1e-4 absolute, warmup 8 + cosine, clip-gnorm 3, `--clip-doc 3`), re-encode with the production quantizer at the shipped K, read on half A of w314's fresh pools.

| file | what |
|---|---|
| `fam316.py` | the arms (tag = family + layer: gate12 gate44 up12 up44 down12 o43 out44 qkv12 q11 v43 k43 o11 out12 qkv44 q43 v11 k11 + down44 = w306's existing arm), keys, shipped K, post pass |
| `qad316.py` | w306's `qad306.py` + several freed tensors (`--free-key K1,K2`), the dense-end read (`--eval-only` + `--free-key` + `--init`), `--eval-sets NAME=GOLDEN[@DOCS.json],...` (several goldens / a document subset in one student build) |
| `probe316.py` | one training arm (2 M rows, the card's flock held by sched316) |
| `requant316.py` | re-encode of the arm's tensor(s) + the release's post passes (writers: C9 into svh; gate / up: swj scales for the arm's tensor and its partner, `--swj`; without it a gate / up arm stops after the jobs and writes `lv-plain`) + swap into a copy of the shipped level + checks (decode error, byte identity of record / suh / svh) |
| `swj316.sh` | the swj level pass of the four gate / up arms (one `rxq.swjfit` over the four plain re-encodes, release settings) |
| `halfidx316.py` | half-A document indices of the fresh pools in golden order (half B is never indexed) |
| `ev316.py` | the reads: `base` (shipped 2.50), `dense` (trained state), `rq` (re-encoded level) on cxA + xcA |
| `sched316.py`, `mkjobs316.py` | the scheduler (card flock, RAM floor 30 GB, `@mem`, `@needs`, `@slot=train:2` = at most 2 trainers) and its job file generator |
| `analyze316.py`, `robust_paired.py` | HL / bootstrap / tail guard (w274's), labels, ranking, probe-price correlation |
| `fetch.sh`, `sync.sh`, `bput.sh`, `env316.sh` | copy results from box2 / ship the code / write a file there / job env |

Run: `./sync.sh; python3 mkjobs316.py | ./bput.sh /data/q27/w316/jobs.txt` then on box2 `cd /data/q27/w316; source env316.sh; setsid nohup $PY code/experiments/316-ftr-family/sched316.py jobs.txt --cards 0,1,2,3 > logs/sched.log 2>&1 < /dev/null &`
(restartable: markers `queue/<TAG>.done|fail`, `touch /data/q27/w316/STOP` = no new job starts). Analysis (VM): `./fetch.sh; python3 analyze316.py data/w316/reads OUT.md --probes <w309 probes.tsv>[,<jc228 slice tsv>] --json OUT.json`.
