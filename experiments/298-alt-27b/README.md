# 298-alt-27b — #260 free-then-requant on the 27B (MLP-down transfer test)

Brief `/workspace/rad-local/workers/instr3/w298.md`, report `/workspace/rad-local/workers/out/w298.md`. Box2 HIP cards 0 + 1, work dir `/data/q27/w298`.

| file | what |
|---|---|
| `qad298.py` | `tools/qad/qad220/qad220.py` + `--free-key KEY --free-eff-lr LR`: that trunk linear becomes dense (fp32 master from the ORIGINAL weight, Adam at an absolute weight lr, own scales dropped); everything else is the V3.1 trainer (data plan, WSD, a8-int8, frozen prefix, `--eval-only`) |
| `requant298.py` | re-encode one MLP-down tensor with the production quantizer (`python -m rxq quant`, v3.toml, level H_in + H_out bn1920, the tensor's own K), swap the record into a copy of the level (symlinks + one rewritten layer file), decode check |
| `chain298.py` | restartable lane: `--mode alt|ctl|zero`, per tensor train → requant → swap, final `--eval-only` on the held-out golden (j217) |
| `paired298.py` | paired per-document reads (`tools/mix/robust_paired.py` of branch `exp/w274`: HL ratio, 90 % document bootstrap, tail guard) |
| `summ298.py` | per-segment table: fixed-eval KL before / after each re-encode (requant retention), requant errors, wall |
| `hash298.py` | per-tensor sha256 of two levels: arm hygiene |
| `sync.sh`, `bput.sh`, `env298.sh` | ship the code to box2, write a file there, job env |

Rerun (box2, after `./sync.sh`; `cp -r /data/q27/w250/build /data/q27/w298/build` once for the JIT cache):
```
source /data/q27/w298/code/experiments/298-alt-27b/env298.sh; cd /data/q27/w298
flock /data/q27/locks/card0.lock $PY code/experiments/298-alt-27b/chain298.py alt --mode alt --layers 40-47 --rows 1e6 --lr 1e-4 --free-eff-lr 2e-4 --card 0 --runs /data/q27/w298/runs
flock /data/q27/locks/card1.lock $PY code/experiments/298-alt-27b/chain298.py ctl --mode ctl --layers 40-47 --rows 1e6 --lr 1e-4 --card 1 --runs /data/q27/w298/runs
```
Restart-safe: finished segments / requants are skipped by their `.done` / `DONE` markers, a trainer resumes from its `state.pt`.

## Result (12-06; details `/workspace/rad-local/workers/out/w298.md`)
j217 KL / scored row: BASE (release) 0.04753, CTL (scales-only, layers 40–63) 0.04269, ALT (free-then-requant of the MLP-down tensors of L40–47 + the same scales) 0.04677, ZERO = BASE bit for bit.
ALT vs CTL: HL 0.9947 (0.9888–1.0005), ratio of means 1.0955, tail guard fired (a few blow-up documents) → pass rule not met (inconclusive; negative on the mean).
Final-lane command lines: `chain298.py {alt,ctl} --mode {alt,ctl} --layers 40-47 --rows 7e5 --lr 1e-4 [--free-eff-lr 1e-4] --extra "--clip-gnorm 3"` (early stop over the default snapshots), `--mode zero`, `--mode base`; partial reads `--layers 40-(39+k) --eval-suffix=-k<k>`.
Analysis: `python3 paired298.py ../../data/w298/evals ../../data/w298/paired`, `python3 kcurve298.py ../../data/w298/evals ../../data/w298/kcurve.md`, `python3 summ298.py ../../data/w298/lanes alt ctl`.
