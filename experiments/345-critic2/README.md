# 345-critic2 — stage-2 critic plan X0–X9 (w345, INDEX #333)

Brief `rad-local/workers/instr3/w345.md`, plan `rad-local/papers/runs/2026-12-10b/stage2/out/critic.md` §3–§4, report `rad-local/workers/out/w345.md`.
Box2 root `/data/q27/w345` (code copy `code/`, `plan/`, `plan-x8/`, `runs/`, `lv/`, `reads/`, `sub/`, `rad-dad1/`, `ana/`, `in/` = queue line files);
dad1 `/data/w345` (X4 reads). Branch `exp/w345` (from `exp/w343`).

| file | what |
|---|---|
| `qad345.py` | qad343 + `--fe-docs` (monitor = a listed doc set, w344's 64-doc `monitor344.json`), heal-mode `--spike-skip` (step undone from a copy of scales + Adam state), `--bf16-mlp-only` (X6) |
| `run345.py` | run343 for w345: `train --plan231 PLAN --fe-docs F --abort-rule` (w344's monitor abort at steps 25 / 50), `--alloc-conf`; `read --read-f16-act / --read-bf16-head / --read-bf16-ffn A-B` (X6) |
| `chk345.py` | CPU check of the trainer's data path (plan231 + fe-docs) before a pair is spent |
| `qed345.py` (box2 copy) | queue.txt editor under queue.edit.lock: `gate` / `ungate` / `del` / `insert-before` / `append` (keeps `@cpu` first) |
| `queue-*.txt` | the W345 queue lines as inserted (x1, x2, x2b, x5, x6, x8, a8br, gos, hold) |
| `mklvl345.py` | KTQ-V1.1 trunk levels at 3.00 / 4.00 (shipped trunk + FIN30 / FIN40 ckpt-1e+07 scales via rxq.swj.apply_level, as w340's v11-2.50) |
| `overlap345.py` | X0.1 per-doc Spearman of FTR (ctl8k) vs V1.1 gains, by chat / plain |
| `p3group345.py` | X0.2 P3 probe split-half / probe-vs-A2 at family × 8 / 16-layer group level |
| `fragile345.py` | X0.3 doc-tag regression of FTR log harm (chat, thinking, turns, tool) |
| `ldgate345.py` | X0.4 LD-A pairs with / without the tokenizer-mismatch doc 14 |
| `gn1audit345.py` | X0.5 step-1 gnorm audit (qad323 grad0-hook bug) |
| `clipdoc345.py` | X0.6 clip-doc events per run / corpus |
| `null345.py` | X1 per-doc null band (python Q1k vs Q16k, radiance TP1 vs python) |
| `spikedocs345.py` | the documents of spike-skipped / high-KL steps of a run (output stays on box2: holds calib / tset ids) |
| `pairs345.json`, `pairs-x4.json` | comparisons for `../343-ftr-long-context/ana343.py` |
| `x4pull345.sh` | VM: dad1 radiance rows → per-doc sums (dad1 `rad2doc345.py`) → box2 `rad-dad1/`, then ana343 on `pairs-x4.json` |
| `dad1/x4psp345.sh`, `dad1/rad2doc345.py` | dad1: re-splice S1 / C-s1 from w308's job tensors onto the shipped container, radiance TP1 reads on the half-A sub-goldens |
| `sync345.sh` | push the code to box2 `/data/q27/w345/code` |

## Rerun
```
experiments/345-critic2/sync345.sh                                     # VM
# box2: the finals-corpus plans (CPU)
python -I /data/q27/w344/code/mkplan344.py /data/q27/w345/plan --rounds 1 --round-rows 2000000 --heal-rows 2000000 --V 2 --Q 8192 --ranks 1 \
  --dedup /data/q27/w344/plan/dedup-corpus.json,/data/q27/w344/plan/dedup-mt.json
python -I code/experiments/345-critic2/chk345.py plan/plans/plan-r01.json plan/ids/monitor344.json /data/q27/w345/chk/r01
# queue lines: experiments/345-critic2/queue-*.txt (insert with qed345.py insert-before W343-T-B8 FILE)
# analysis: python -I code/experiments/343-ftr-long-context/ana343.py code/experiments/345-critic2/pairs345.json --out ana/x345.json
```
