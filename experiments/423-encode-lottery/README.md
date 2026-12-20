# 423 — the encode lottery on Qwen3.8-27B (w437): seed variance of a re-encode, where it lives, best-of-N rotation signs

Report: `rad-local/workers/out/w437.md`. Raw results: `data/encode-lottery/raw/` (reads, picks, per-tensor tool records, queue, driver logs, level maps);
slices + ledger lines: `data/encode-lottery/slices/`.

## What
- Level: Qwen3.8-27B trunk at the shipped KTQ-V1 2.50 allocation (w214 `map214.json`), ktquant root 3 (c6af85c) **psp off**, the ktqar root-3 tool call
  otherwise (`--scaled-hessian`, sigma 0.005 layer-input group / 0.025, `--hout bn1920`, `--tile-cd 3` on attn q, `--block-order auto`), one `--seed S`
  for every tensor (su = signs(2S+1), sv = signs(2S+2): all tensors of one width share them); no C9 / swj. Head, GDN a / b, embedding: as the shipped 2.50 reads.
- Arms: s0 / s1 / s2 (seeds 0 / 1 / 2), s0r (seed 0 again: run-to-run), u1 / v1 (seed 0 with su resp. sv from seed 1, layers 0–7 and 24–31 only;
  ktquant `wip/w437-sideseed` c524026, env `KTQ_W437_SEED_U` / `_V`, unset = c6af85c bytes).
- Levels are per-layer files; swaps are symlink levels (`level437.py mix`), tensor-group swaps rewrite only the swapped layers (`level437.py part`).
- KL: qad323 `--eval-only` (= run343 read: bf16 KV, A8 int8, 1,024-token segments with state) on the calib golden, scored positions only (gen mask), two slices:
  **fit437** (selection, 142 docs, 207,780 scored rows) and **held437** (judging, 132 docs, 201,676), calib fit + search, whole docs ≤ 16k tokens, least-used first.

## Scripts (box2 `/data/q27/w437/code`)
| script | what |
|---|---|
| `slices437.py KLD GEN OUT` | the two slices (+ manifest, ledger lines) from the calib golden's kld.json / gen.u8 (VM, CPU) |
| `encode437.py ARM --seed S [--seed-u U] [--seed-v V] --layers LO-HI --card N` | one exl3v3_tool process a tensor, restartable (done markers) |
| `level437.py arm ARM [--base ARM0]` / `mix NAME DEFAULT LO-HI:ARM ...` / `part NAME BASE SRC LO-HI GROUP` | read-path levels |
| `read437.py NAME LEVEL [--sets fit437,held437] --card N` | full-model KL read |
| `driver437.py CARD` | queue worker (`queue.txt`: `ID<TAB>FLAGS<TAB>CMD`, flags `@cpu`, `@needs=A+B`); card steps under `locks/card<N>.lock`; `touch STOP` stops |
| `ana437.py reads [--out P]` | paired tables: pooled ratio + 90 % doc-bootstrap CI, HL, mean / sd (plain + robust) of per-doc ln ratios, without the top doc, block-swap additivity / split halves |
| `pick437.py reads OUT` | per-block best-of-N picks on fit437, rules `pooled` and `meanlog` (fixed before the s2 swaps were read) |
| `proxy437.py enc OUT [ARM ...]` | per-tensor E_in (proxy_record) / E_out (proxy_2s) and record md5s from the tool lines |

## Rerun
```
# box2: build the tool (ktquant wip/w437-sideseed): HIPCC=/opt/rocm/bin/hipcc ROCM_PATH=/opt/rocm native/tools/build.sh /data/q27/w437/build/tool
# lv/shipped = symlinks to /data/q27/w214/lv/2.50/trunk + a level437.json; queue lines as in data/encode-lottery/raw/queue.txt
cd /data/q27/w437; for c in 0 1; do setsid nohup /data/q27/venv/bin/python code/driver437.py $c > logs/driver-$c.log 2>&1 < /dev/null & done
/data/q27/venv/bin/python code/ana437.py reads --out ana437; /data/q27/venv/bin/python code/pick437.py reads picks437.json
```
