# #472 (w485): `cub` kernels, activation type and IQ8R per tensor
Kernel and plugin code: radiance-ktq branch `wip/w485-cub-tensor` (`33182d7`, on keptn main `ef305bb`), not in this repo. Raw results: `data/cub-tensor-472/`.

| file | what |
|---|---|
| `q1b.sh` (box2), `q1.sh` (dad1) | kernel timings: mad, cub, stock int8 / IQ8R (`bench_i8.cpp`), 3 rounds |
| `iq8r485.py`, `mk485.sh` | the 27B test files from the shipped 2.50; `int8rec375.py` (#365) must lie beside it or on `$INT8REC` |
| `run485.sh` | made the KL reads base / I / S / A; its bench part is replaced (prompt directory gone) |
| `group485.json`, `job485.sh` | labq group: control build and read, mad output digests, 3 speed passes |
| `kl485.py` | KL tables; needs `tools/eval/typical.py` and `corpora/packs/packs.py` beside it |
| `loops.py` | instructions in a kernel's inner loop |

Order: `mk485.sh`, `run485.sh` (reads), `labq submit group485.json`, `kl485.py GOLD RES OUT.json`.
