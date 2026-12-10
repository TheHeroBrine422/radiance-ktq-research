# 313 — f2s allocation (keptn's two-sided-proxy knapsack) on the 27B at 2.50 (w327, 12-10)

The idea (keptn, Ripple-65B): skip the single-tensor KL probes and run the knapsack directly over the quantizer's two-sided proxy
`proxy_err_2s`, weighted by the block's output-energy share, with a floor on fragile layers. Here it is tested at 2.50 against the shipped
KTQ-V1 2.50 pick at exactly equal trunk bytes. 4.00 is not tested: the per-(tensor, K) option store of the ladder is gone, and K2–3 prices
cannot be extrapolated to K3–6.
Report: `rad-local/workers/out/w327.md` (lab-local). Runtime cost: none (allocation only; same format, kernels and trunk bytes).

## Result (12-10): negative
At equal trunk bytes, HL vs the shipped 2.50 was F-nonorm 1.268 [1.220, 1.314] (F-CX A) / 1.244 [1.211, 1.279] (F-XC A) and F-norm 1.263 / 1.236, and the same against its
same-code re-encode. Both variants move ~3.5 Gbit out of layers 48–63 (mean K 3.06 → 2.5). The summed proxy fell 22 % while KL rose 25 %.
Summaries: `data/w327/reads327.json`.

## Files
| file | what |
|---|---|
| `energy327.py` | per-layer output energy of the token mixer vs the MLP on the bf16 model (CPU, transformers, hooks), first 16 fit-pool calib docs cut to 1,024 tokens → `data/w327/energy327.json` |
| `knap327.py` | prices (log2 f2s piecewise-linear over the w309 K2 / 2.5 / 3 levels, family-median slopes outside) + leave-one-out fit check + greedy marginal knapsack (separable, convex) at the shipped 2.50 trunk bits; variants F-norm / F-nonorm (both floored) → `data/w327/knap327.json`, `fitcheck327.json`, `<variant>_K.tsv` (changed keys), `<variant>_full_K.tsv` |
| `quantmix327.py` | w323's quantmix323.py reading per-key K from a TSV (same quantizer, v3.toml refit on, seed 0) |
| `mkjobs327.py` → `jobs327.txt` | the 17 sched323 lines (inserted at the top of box2 `/data/q27/w323/queue.txt`): encode → asm323 → one swj323 pass → rxq.post apply → ev323 reads (cxA, xcA, oodA) → keep the quantizer log, delete level / final / jobs |
| `checkprice327.py` | fitted price vs the f2s the quantizer measured at the picked K → `data/w327/<variant>-pricecheck.json` |
| `analyze327.py` + `robust_paired.py` (w323 copy) | paired HL vs `base2.50` and `mix2.50-on-s0` (w323's reads, same machine and path) → `data/w327/reads327.json` |

## Rerun
1. `python3 knap327.py data/w327 --energy data/w327/energy327.json` (VM; inputs `data/w327/in/`: the w309 job logs, map214-2.50.json).
2. Copy `quantmix327.py` and `data/w327/<variant>_full_K.tsv` to box2 `/data/q27/w327/`; insert `jobs327.txt` at the top of the w323 queue (under `flock queue.edit.lock`).
3. Pull `/data/q27/w323/reads/{base2.50,mix2.50-on-s0,w327-F-norm,w327-F-nonorm}/eval-*.json`, then `python3 analyze327.py READS data/w327/reads327.json`.
