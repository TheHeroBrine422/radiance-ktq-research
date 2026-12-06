# 296 — kernel performance pass 6, worker 2 (w296)

Qwen3.8-27B EXL3-V3 (host-embed files 2.00 / 4.00) on box2 (R9700s at 210 W, cards 2-3 only: 0-1 are the QAD queue's), stock radiance
**v2.6.0** (`/data/q27/w300/sdk260`) + keptn's oot repo, branch `hero/performance-optimizations-3` (worktree `forks/radiance-exl3-oot-3`;
rebased by the lead onto PR #150 `afe284d`). Results and reasoning: the w296 report (`rad-local/workers/out/w296.md`) and
`docs/PERFORMANCE.md` on the branch ("Pass 6b (w296)").

## Builds

| name | tree | what |
|---|---|---|
| `b6` | `afe284d` | the new -2 (PR #150), base of the rebased -3 |
| `h6` | `423e238` | -3 as rebased (w295's commits on `afe284d`) |
| `fv` / `fin` | `bf16035` (FV-A3 on `h6`) | qwen35_ktq: the last layer on a step's output rows only (prefill); `fin` = its verify_oot tree (`verifyc.sh`) |
| `h6q` | `h6`'s qwen35_ktq.so built by `bq.sh` | byte-identical to `home-h6`'s (md5): the bq path builds the same plugin |
| `fvd` | `fv` + debug prints | found the test-pin problem (below); not a result |

`home-NAME` = full install (`inst.sh`) for b6 / h6; `home-fv` = `home-h6` with `architectures/qwen35_ktq.so` from `bq.sh fv`
(`mkhomeq.sh`: a change to the qwen35 plugins only).

## Files

The harness is w295's (`experiments/295-perf6/`, tag `archive/exp/w295`), paths renamed to w296 / 2.6.0; new or changed here:

| file | what |
|---|---|
| `env.sh`, `bsrv.sh` | cards 2-3 only (TP4 refused) |
| `bk.sh`, `inst.sh`, `verify.sh` | `source /data/q27/tools/build-env.sh` (ccache) and the build trees in `$RAMBUILD/w296` (symlinked from the work dir; `verify.sh` passes the RAM path to verify_oot.sh, which needs a fresh dir) |
| `bq.sh` | the qwen35 plugins + their host test (`qwen35_ktq_test`) of one tree |
| `mkhomeq.sh` | home-NAME = home-BASE with the new qwen35_ktq.so |
| `isa296.sh` | finishing ISA checks on verify-NAME/full: libr4d/isa `selftest.sh` / `res.sh` / `waterfall.sh` (v2.6.0 source), `spillelf.py`, `rescmp.py`, radisa check-tree over the ktqi HIP files, `radisa-cmp.py` against w300 / w301's base read (`g` = afe284d's code) |
| `rescmp.py`, `radisa-cmp.py`, `spillelf.py` | w301's tools (copied from box2 `/data/q27/w300`) |
| `pairsum.py` | interleaved A / B pairs of bench61 rows -> per-unit ratio, mean, min / max |
| `list-re.txt` | the head split's re-read on 2.6.0 (TP2 b6 vs h6, lp, TP1 one pair) |
| `list-fvA.txt`, `list-fvB.txt`, `list-fvT.txt` | FV-A3 first queue: **ran with FV-A3 off** (the test pin bug): kept as an A/A read of the e2e noise (`v-*` tags) |
| `list-fv2A.txt`, `list-fv2B.txt`, `list-fv2C.txt`, `list-fvT.txt` (`w-*` tags) | FV-A3: lp at MBT 2048 / 128, interleaved prefill pairs (8k / 32k, 2.00 / 4.00), DFlash2 on, TP2 |
| `verifyc.sh` | the CPU half of verify.sh (verify_oot + chain audit) for a head whose HIP is unchanged |
| `chain*.sh` | the box2 drivers as run (restartable; chain1 builds + verify, later ones the e2e queues) |

## Rerun

```
./sync.sh b6 afe284d && ./sync.sh h6 423e238 && ./sync.sh fv <the FV-A3 commit>
ssh box2: cd /data/q27/w296 && bash chain1.sh                  # bk / inst b6 h6, verify.sh h6 (card 3)
ssh box2: bash isa296.sh h6                                     # ISA checks + radisa
ssh box2: bash bq.sh fv && bash mkhomeq.sh fv h6                # FV-A3 home
ssh box2: bash runspeed.sh list-re.txt; bash runspeed.sh list-fv2A.txt & bash runspeed.sh list-fv2B.txt; bash runspeed.sh list-fvT.txt
ssh box2: python3 pairsum.py res r b6 h6; python3 pairsum.py res w h6 fv; python3 lp293cmp.py res/w-h6-q2-tp1-lp.lp.json res/w-fv-q2-tp1-lp.lp.json
```

## Data

`data/verify/` verify / chain audit summaries, `data/isa/` libr4d/isa outputs (res.sh table, waterfall, spill read, rescmp),
`data/radisa/` radisa vs base compare + its run log, `data/res/` bench61 rows (+ yaml, greedy, lp; `*.skip` = rows not run), `data/e2e-re.txt`
(head split b6 -> h6), `data/e2e-fv.txt` (FV-A3 h6 -> fv), `data/aa-noise.txt` (the queue that ran with FV-A3 off: A/A), `data/lp.txt` (lp293 reads).
