# 354 — allocation from fitted prices (w354, INDEX #342)

Brief `rad-local/workers/instr3/w354.md`, report `rad-local/workers/out/w354.md`, pre-registration `PREREG.md` (+ amendments, all before any read).
Box2 root `/data/q27/w354` (`code/` = this worktree's sync, `cand/` candidate levels, `price/<size>/` passes, `a2chk/`, `arms/`); reads under
`/data/q27/w343/reads/w354-*` (run343.py read). Small results in `data/w354/`.

| file | what |
|---|---|
| `mkcand354.py` | K_s − ½ / K_s + ½ candidate maps per shipped size (quantmix327 KTSVs, `data/w354/cand/`) |
| `mkjobs354.py` | w323 queue lines: `enc` (quantmix327 → asm323 → swj323 per candidate → rxq.post apply), `price` (two-card pass via pair343.sh: run + holder), `arms` (link354 → quantmix → asm → swj → apply → F2 reads), `base` (shipped reads of 3.00 / 4.00) |
| `qedit354.sh` | replace every W354-* line of w323's queue.txt by a file's lines, at the top (under the queue edit lock) |
| `price354.py`, `price354.sh` | the single-pass price harness: qad220 + a `Tap` autograd function on every trunk QLinear output; in the backward, per candidate, d_r = dy_r · (y_c − y_s) on the checkpoint-recomputed input; first order Σ d, second order ½ Σ d² per unit (stacked units summed per row first) per segment; importance-sampled segments; RSS watch in the .sh |
| `a2chk354.py` | first-order <G, ΔW> / steps from w308's A2 gradient files for the same moves (CPU) |
| `hist354.py` | the V3 search history (#183 v3b coordinator dir) → `data/w354/hist/hist354-v3b.npz` (search-role slices only) |
| `fit354.py` | `prices` (per unit × candidate P1 / P2 + document-bootstrap CIs + second-order e-curves), `fit` (pairs, nested NNLS ridge models, CV by search round and document halves), `knap` (greedy on convexified per-unit price curves at the shipped bits, menu K_s ± 1 in 1/8) |
| `link354.py` | hard-link candidate job outputs into an arm's job dir where the K matches |
| `pairs354.json` | ana343.py comparisons (arm vs shipped on F2-CX A / F2-XC A) |
| `sync354.sh` | VM → box2 code sync |

## Rerun
```
./sync354.sh                                                     # VM
python3 mkjobs354.py enc 2.50 > j.txt; python3 mkjobs354.py price 2.50 45 >> j.txt   # + qedit354.sh j.txt on box2 (touch /data/q27/w354/GO-P for the passes)
python3 fit354.py prices --size 2.50 --npz price354.npz --maps ../../data/w354/maps --out prices-2.50.json
python3 fit354.py fit --prices prices-2.50.json --hist ../../data/w354/hist/hist354-v3b.npz --f2s ../../data/w354/f2s --maps ../../data/w354/maps --out fit-2.50.json
python3 fit354.py knap --fit fit-2.50.json --prices prices-2.50.json --maps ../../data/w354/maps --f2s ../../data/w354/f2s --size 2.50 --model M1_e2fam --out arms/
python3 mkjobs354.py arms 2.50 fit,e2only                        # KTSVs in /data/q27/w354/arms/2.50-<arm>_full_K.tsv first
python3 /data/q27/w343/code/experiments/343-ftr-long-context/ana343.py pairs354.json --out ana354.json   # box2
```
