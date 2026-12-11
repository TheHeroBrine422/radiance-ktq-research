# 346 — non-QAD bundle from the log mining (w346, INDEX #334, 12-11)

Report: `rad-local/workers/out/w346.md` (lab-local). Raw small results: `data/w346/` (item1 reads / goldens' index files, item2 stats + results, item3 per-request raw, item7 inputs + output, item8 inventory). Nothing here changes a quantizer, format or kernel; the one runtime
proposal (f16 GDN state cache default) is a flag that already exists in radiance / keptn's `qwen35_ktq`.

| item | what | files |
|---|---|---|
| 1 GDN state | bytes (`bytes1.py`); native radiance reads f32 vs f16 state at chunk 2048 / 64 (`score346.sh`, `drive1.sh`, `drive1b.sh` on dad1; `rad346.sh` on box2 for LD-A via w323's scheduler); per-token rounding emulation in the trainer read path (`fused_round346.py` = FLA's fused-recurrent forward + a rounding line, `stateemu346.py`, `ev346.py`, unit test `test_stateemu346.py`); analysis `lib/perdoc346.py` (per-doc sums, paired HL + 12-10 tail rule), `lib/bands346.py` (position bands), `lib/cmppy346.py`; rule `item1/PREREG1.md` | `item1/` |
| 2 per-expert K | `collect346.py` (colo: first 4 layers of Qwen3.5-35B-A3B, per-document per-expert N / Σw²‖y‖² / Σ‖x‖²), `wrms346.py`, `heldout346.py` (random-half + cross-domain held-out check; rule in its docstring), `loco346.py` (leave-category-out), `place346.py` (placement × quality model; `dl346.py` fetches the shards), `bw346.hip` (card / PCIe / zero-copy bandwidth), `drive2.sh` (keptn r0.6.3 `test_moe --bench` expert GEMVs on dad1) | `item2/` |
| 3 speculation | `drive3.sh` / `drive3b.sh` / `drive3c.sh` (w332's `run332.sh`, spec on / off via `num-speculative-tokens=0`, f16 state), `sum3.py` | `item3/` |
| 7 f2s re-solve | `PREREG7.md` (before data), `resolve7.py` (inputs `data/w346/item7/in/` = w327's f2s logs + picks, kfit3 fit129c, menu129) | `item7/` |
| 4, 5, 6, 8 | read-outs / estimates / inventory only: see the report; `data/w346/item8-goldens.jsonl`, `item8-turns.txt` | — |

## Rerun
- Item 7: `python3 -I item7/resolve7.py data/w346/item7/in data/w346/item7/resolve7.json` (CPU, seconds).
- Item 2a: on colo `python3 dl346.py` (HF shards of Qwen/Qwen3.5-35B-A3B holding the embedding and layers 0-3, ~42 GB), `python3 collect346.py OUT.npz --docs 900 --threads 32` (44 min), `python3 wrms346.py`; then on the VM `python3 -I heldout346.py stats.npz out.json`, `loco346.py stats.npz x`.
- Item 2b: `python3 -I place346.py ds41|qwen OUT.json hw.json [--sens]`; bandwidths: `hipcc -O3 --offload-arch=gfx1201 bw346.hip -o bw346` and run under the card lock; GEMVs: build keptn `ktq-2.7.0-r0.6.3` (`cmake -DKTQ_BUILD_HIP=ON -DKTQ_BUILD_TESTS=ON` with only `KTQ_BUILD_KERNELS` on, `--target test_moe ktqi`), `test_moe ktqi.so --bench --shapes SUBSTR --tokens 1,4,8,16 --rate K --cold N`.
- Item 3: dad1 `RES=... run332.sh FILE TAG greedy [--extra "num-speculative-tokens=0"]` (see `experiments/332-acceptance/`), then `python3 -I item3/sum3.py RES ON_TAG OFF_TAG [out.json]`.
- Item 1: dad1 `item1/score346.sh NAME RAD GOLDEN f32|f16 CHUNK MAXLEN` (sub-goldens: `golden_pick.py` of w342 on the half-A document lists), box2 `item1/rad346.sh` (LD-A) and `item1/ev346.py NAME --emu f32|f16|bf16` (scheduler lines `W346-*` in `/data/q27/w323/queue.txt`); analysis `lib/perdoc346.py` / `lib/bands346.py` / `lib/cmppy346.py`.
