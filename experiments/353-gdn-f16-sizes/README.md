# 353 — GDN recurrent state in f16 at 4.00 and 5.00 bpw (w353, INDEX #341, 12-12)

Repeats w346 item 1 (`experiments/346-nonqad-bundle/`, `exp/w346`) at the shipped KTQ-V1 4.00 / 5.00 containers. Report: `rad-local/workers/out/w353.md` (lab-local). Rule written before data: `PREREG353.md`.
Raw small results: `data/w353/` (`reads/` = radiance `--kld-ref` summaries + per-document sums, `reads-py/` = per-token emulation per-document sums, `gen/` = item-3 generations (ids, logprobs, top-20) + comparison JSONs, `verdicts/`, `golden/` = index files of the goldens, `item1-summary.json`).

| item | what | files |
|---|---|---|
| 1 native flag | `state-cache-dtype f16` vs f32 on LD-A (c2048), LC-A (c2048, c64), F-CX A (c64); box2 via w323's scheduler | `drivers/rad353.sh` (one radiance --kld-ref read), `lib/pull1.sh` + `lib/ana1.py` (paired HL via `lib/perdoc346.py`, `lib/robust_paired.py`; bands `lib/bands346.py`), `drivers/verdict353.py` (LD-A: output check + verdict line) |
| 2 per-token upper bound | w346's per-token rounding emulation (`experiments/346-nonqad-bundle/item1/stateemu346.py`, `fused_round346.py` on box2 `/data/q27/w346/code`) at the 4.00 level | `drivers/ev353.py` (ev346 with `--size`), `drivers/verdict353emu.py` |
| 3 generation time | radiance server, spec off, bf16 KV, state f32 / f16 / f32-with-chunk-64 control; 20 LC-A chats' last assistant turn, greedy + sampled, top-20 logprobs per generated token | `drivers/gen353.py`, `drivers/gen353box.sh` (box2), `lib/ana3.py` (aligned-prefix top-20 KL), `lib/ana3b.py` (f16 minus control), `lib/pull3.sh` |

Rerun item 3 on one box: `python3 -I drivers/gen353.py --file X.rad --tag T --state f32|f16 [--chunk 2048|64] --corpus <lcA corpus.jsonl> --res DIR --sdk <radiance 2.7.0 sdk> --home <keptn r0.6.3 home> --card N [--modes sample --seed-base S]`, then
`python3 -I lib/ana3.py BASE_DIR ARM_DIR LABEL --scale <LC-A KL to bf16 of that file>` and `lib/ana3b.py BASE ARM CONTROL LABEL --scale ...`.
Item 1: queue lines `rad353.sh NAME RAD GOLDEN f32|f16 CHUNK MAXLEN` (box2 scheduler, CARD in env), `lib/pull1.sh`, `lib/ana1.py`.
