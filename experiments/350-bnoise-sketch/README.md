# 350-bnoise-sketch (w350, INDEX #338)

Gradient noise scale B_noise (McCandlish et al. 2018, B_simple = tr Σ / |G|²) of the FTR testbed's 4 freed tensors (down4 / o19 / out36 / down52), from
per-document gradient sketches over all ~1,300 documents of a 200-step no-update run — replacing w347's two-batch estimator (|G|² < 0 in ~75 % of its
~10-document batches).

| file | what |
|---|---|
| `qad350.py` | `qad347 --measure-only` + per-document block count-sketches (fixed seeded ±1 signs, flattened tensor reshaped to (−1, m) and summed over rows; m = 131,072 per tensor) and the exact \|g_d\|² → `OUT/sk350.f32` + `OUT/sk350.jsonl`; every 5th document an in-run sketch check vs the previous one (exact ⟨g_d, g_prev⟩) |
| `bnoise350.py` | N×N sketch Gram → row-weighted \|G\|² from distinct-document pairs only, tr Σ per row (leave-one-out ⟨g_d, G⟩), B_noise in positions / documents, SNR at our batch; w347's equal-weight document unit as a secondary read; per tensor; 90 % bootstrap over documents; sketch check; sketch-free step check (exact step \|G_step\|² vs prediction) |
| `run350.py` | one measurement run with w347 BN2-v11's exact trainer command (from its `run343.json`), script → qad350, OUT → `/data/q27/w350/runs/NAME`, no state.pt; `--take-pair` takes two free card locks directly (lead 12-12: ahead of every waiting line) |
| `test350.py` | CPU tests (sketch inner products on 5120×6144 pairs within 2 %, unbiased over seeds; the document path on test347's fake host; the estimator recovers a known B with exact and sketched Grams) |
| `sync350.sh`, `queue-w350.txt` | code push to box2, queue lines (the v11 run itself was launched directly, see the report) |

Rerun (box2):
```
python3 test350.py                                   # VM, CPU
bash experiments/350-bnoise-sketch/sync350.sh
cd /data/q27/w350; setsid nohup $PY code/experiments/350-bnoise-sketch/run350.py v11 --take-pair > logs/T-v11.log 2>&1 < /dev/null &
$PY -I code/experiments/350-bnoise-sketch/bnoise350.py v11=runs/v11 --json ana/bnoise-v11.json [--max-step 100]
```
Estimator (row-weighted, = the trainer's step gradient Σg / Σn): |G|² = Σ_{a≠b} K_ab / Σ_{a≠b} n_a n_b; h_d = g_d − n_d G; tr Σ_row = mean |h_d|² / n̄;
a batch of R positions has E|Ĝ − G|² = tr Σ_row / R, so B_noise = tr Σ_row / |G|² positions and SNR(R) = R / B_noise.
Window note: like BN2-v11 the gradient is the trainer's (8k windows, state carried, gradient detached between windows): a measurement, not a training run.

Result (V1.1 start, 12-12; raw in `data/w350/v11/`): |G|² = −8.1e-6 [−1.4e-4, 1.4e-4] over 1,342 documents (unresolved), tr Σ_row 1,213 →
B_noise ≥ 5.2M positions (90 % lower bound), SNR at our 10.2k-position batch ≤ 0.002; exact consecutive-pair check (`pairchk350.py`) |G|² 1.8e-5
[2.2e-6, 6.1e-5] → B ≈ 3.9M positions with the median per-step noise. Shipped-level point and FV step-40 point: see the w350 report / screens.log.
