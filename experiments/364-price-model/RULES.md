# 364 — pre-registration (w364, INDEX #354; written 12-13 before any design-mix read)

Brief `rad-local/workers/instr3/w364.md` + `common-1210.md`. Everything below is fixed before the first read of a design or held-out mix. Changes after the first read are
amendments, listed at the end with their date and the data they came after.

## Units, bands, design (what is read)
- **Units:** the 336 trunk units of the shipped V1 2.50 pick (w354's `map-2.50.json`, refit-off default path: quantmix327 production quantizer, seed 0, → asm323 → swj323 →
  rxq.post apply, the path of w354's arms). A unit moves to K_m = K_s − ½ or K_p = K_s + ½ (clipped to [1, 7]; the 3 units whose K_s − ½ clips at 1.0 step −0.25 / −0.375 /
  −0.375: the actual step Δ_mi is used everywhere). Stacked gate/up share one K. The shipped pick itself is never re-encoded: every mix is a union of the K_m / K_p encodes of
  the same per-key job (hard links), so there is no s = 0 arm; the shipped reads are the existing `base2.50` reads (F2-CX A, F2-XC A, LC A).
- **Bands (24), a deviation from the brief's ~30 with a reason:** gate_up × 4 depth quartiles of the 64 layers, down × 4, GDN qkv × 4, GDN z × 4, GDN out × 4, full-attention q / k / v / o × 1
  (16 layers each) = 24. With 26 band-level design mixes, 24 bands + the intercept are all estimable by OLS; 28–30 bands (attn by depth halves) would not be. `units364.py`, `data/w364/units364.json`.
- **Design mixes (32), `mkdesign364.py` seed 364:** D01–D26 band-level Rademacher (all units of a band share the sign; byte-balanced: |bits − shipped| ≤ 0.1 % of the trunk bits;
  D-optimal exchange over a pool of 59,709 balanced vectors, each band + in 12–14 of 26, max |column corr| 0.46); W01–W06 within-band (exactly half + / half − inside every band, so
  bytes are exact and the band sums are ~0: they identify the gradient calibration b and the unit residual τ; W01–02 pure random, W03–04 tilted by the second-order price g2, W05–06
  tilted by the first-order price g1: signs follow −z(g within band) + N(0, 1)).
- **Held-out validation mixes (5), never fitted before the validation verdict:** H1–H3 fresh band-level random byte-balanced vectors, H4–H5 fresh within-band random (balanced).
  Read on F2-CX A; **also on F2-XC A** (the second-slice read; diagnostic only, no gate).
- **Reads:** `run343.py read` (qad323 --eval-only, the trainer's a8-int8 forward, bf16 KV, scored gen rows) on F2-CX A, F2-XC A for H1–H5; vs the existing `base2.50` read of the same
  golden / docs. Half B is never read. LC-A and F-OOD A: only for the final candidate of step (b).

## Response and noise
- **y_m = log( Σ_docs KL_mix / Σ_docs KL_ship )** on the common scored documents of F2-CX A (row-weighted ratio of means, the allocation objective; additive in the price domain).
  Secondary (reported, fitted as a robustness arm): log HL ratio of per-document KL sums (ana343 / robust_paired). Both kept per mix in `data/w364/reads/y364.json`.
- **Noise = the joint document bootstrap (revised 12-13, before any read; the first version was an independent SE per mix):** one resample of the common documents for the shipped read and for all
  mixes at a time (4,000 resamples), giving the covariance Ω of the response vector (`ana364.py`, `_joint`). Heavy-tailed documents move every mix the same way, so the mixes' errors are strongly
  correlated (a test pair of w354 arms: 0.63) and independent per-mix SEs would overstate the noise of between-mix differences. The model is y ~ N(signal, Ω + σ_x² I); the common mode is absorbed by c0.
  Reference: the #353 per-move noise (≈ 2.3 % log KL on a full slice) for unit-level moves; the band-level moves here are far larger.
- **σ_x:** excess read / model-misfit noise (nonlinearity, encoder randomness), fitted.

## Model (the brief's default; deviations are written)
Per mix m with steps Δ_mi (K_mix,i − K_s,i, ±½ except 3 clipped):
  y_m = c0 + λ · bits_m + Σ_i Δ_mi β_i + ε_m,    β_i = a_band(i) + b_fam(i) · g_i + u_i
- c0 an intercept (the curvature / second-order cost of moving every unit by ±½: identical for all mixes up to the clipped units — brief has none; added, with a reason: all mixes move all units);
  bits_m = Σ_i numel_i Δ_mi / Σ_i numel_i (the residual byte imbalance, ≤ 0.1 % of bits; λ its slope, so the model is judged at equal bytes).
- g_i = the price slope per K of unit i from w354's 2.50 price pass (`units364.py`): **g2** second-order (e-curve, `e2(K_p) − e2(K_m)` per K) and **g1** first-order (P1_p − P1_m per K), both
  divided by KL_REF = 0.0552, so a calibrated price has b = 1. Test g2 only, g1 only, both (two b per family, shared prior).
- a_band ~ N(0, σ_a²) (24 bands); b_fam = b̄ + δ_fam, δ_fam ~ N(0, σ_b²) (9 families: gate_up, down, gdn qkv / z / out, attn q / k / v / o); u_i ~ N(0, τ²) with **one τ for all bands**
  (the brief's τ_band: 24 variance components cannot be fitted from ~32 reads; τ per family is the fall-back test). Vague normal priors c0 ~ N(0, 1²), λ ~ N(0, 0.1²) per 0.001 of relative bits, b̄ ~ N(0, 20²)
  (b̄ = 1 would be a calibrated price; w354's e2 sums are 5–10× below the quadratic curvature, so b̄ ≈ 3–10 is plausible). Hyperpriors: σ_a, τ ~ half-normal(0.01) (per unit per K: whole-network scale 1.39 / 336 ≈ 0.004), σ_b ~ half-normal(1), σ_x ~ half-normal(0.02).
- **Fit: Bayesian, exactly marginalized.** y ~ N(Hφ_fixed, Σ(σ)) with a_band, b-deviations and u integrated out analytically; the 4 hyperparameters (σ_a, σ_b, τ, σ_x) by adaptive
  random-walk MCMC (8 chains × 6,000 draws, R̂ < 1.05 required) on the marginal likelihood; per hyper-draw the Gaussian posterior of all 336 β_i (full covariance). REML point estimates of the
  hyperparameters are reported next to the posterior medians. CPU only (`fit364.py`, hand-rolled; numpyro / pymc not installed).
- **Interaction test:** two pooled terms γ_f Σ_{b<b'} s_b s_b' over band pairs of the same family (different depth) and over band pairs of the same depth band (different family), s_b = the band's mean
  signed step; kept only if the leave-one-mix-out predictive log density improves (paired, 90 % bootstrap CI over mixes excludes 0); otherwise dropped and reported.
- **Comparison models (same machinery):** band-only (β_i = a_band), gradient-only (β_i = b_fam g_i, no a, no u), band + gradient (no u), full. Also the fit with and without the #183 search-history
  pairs at 2.0–2.75 as extra rows (their own noise SE; the pairs are not ±½ moves: their step vectors are the real K differences between the evaluated mixes; `hist354.py` data) — **reported, not gated**.

## Validation (a) — decides whether a re-solve is attempted
Fit on the 32 design mixes only; predict the 5 held-out mixes (joint Gaussian conditional given the design mixes, including Ω and σ_x; 90 % PI from the pooled theta draws; the predictive keeps the shared-document correlation with the training mixes, so it is a statement about this slice). Report predicted vs measured per mix, coverage, R², for
the full model, band-only, gradient-only, band + gradient.
- **R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ_held-out)²** over the 5 held-out mixes (variation about their mean; the intercept alone scores ≤ 0).
- **(a) passes iff ≥ 4 / 5 held-out y inside the 90 % PI AND R² > 0.5** for the full model (and then the full model's R² also has to be ≥ the best of band-only and gradient-only minus 0.05, else
  the combination adds nothing and (b) uses the better simple model — reported).
- Also reported (no gate): band-level (H1–H3) and within-band (H4–H5) held-outs separately; the within-band component alone (measured y minus the band-aggregate prediction vs the g-term + u prediction);
  H1–H5 on F2-XC A vs the F2-CX A prediction (slope, scatter).
- If (a) fails the whole experiment is reported as a null / negative for the combined price model; no knapsack is built.

## Re-solve (b) — only if (a) passes, rules fixed now (`resolve364.py`)
- **Final fit:** refit on all 37 mixes (the held-out included: the validation verdict is in) and draw 400 joint β samples (one per sampled θ).
- **Trust region:** each unit's step stays inside its encoded range on the 1/8 K grid (the model is only interpolated); swaps are **exact equal-bit pairs**: unit i up by s_i ∈ {1/8, 1/4} K, unit j down by
  s_j = s_i · numel_i / numel_j (must be a multiple of 1/8 inside j's range), so the trunk bits are unchanged exactly. Gain per draw = −(s_i β_i − s_j β_j) in log KL.
- **Candidates:** swaps with P(gain > 0) ≥ 0.95 (one-sided; the 90 % two-sided CI excludes 0), ranked by posterior-mean gain, greedy, no unit in two swaps; nested candidates top-5, top-10, top-20 and all credible,
  each kept only while the summed gain (joint draws) has P(gain > 0) ≥ 0.95 and its 90 % CI lower bound > 0.
- **Read:** the largest nested candidate that is kept, on F2-CX A (decides) + F2-XC A (confirms) + LC-A, paired vs the shipped 2.50 reads (HL ratio, 90 % document bootstrap CI, tail guard per common-1210, absolute KL
  change next to every ratio). The unmoved units need the shipped K encoded (the shipped job files are gone: one whole-pick re-encode, ~1 card-h, plus swj). **pass = CI upper < 1 on both F2 pools and the guard
  clean**; HL < 1 with CI crossing 1 = positive but unconfirmed; CI covering 1 = null; lower > 1 = negative. A re-encode control of the shipped pick on the same path is read with it.
- Byte distance to the shipped pick reported for every candidate; half B never read; F-OOD A report-only.

## Data
Prices: w354's 2.50 pass (train214 pool, never F2). Design mixes and held-out: judged only on F2-CX A / F2-XC A (shipped reads exist). The design mixes are fit data for this model; the held-out mixes are never used
in the fit; (b)'s candidate is a fresh object on the judge slices (the slices have been read once for each of the 37 mixes, so (b)'s read is not independent of the fit data on the same documents: stated risk; LC-A is
the untouched slice for it). No half B. No training in this experiment (training-context rule: not applicable).

## Amendments
12-15, after all 37 reads were read and the fit / validation (a) were run, no rule above changed. Added after the data, diagnostics only (not gates): `analyze364.py` (tables, band prices), `withinband364.py` (GLS of b from the 8 within-band mixes), the F2-XC A diagnostic and the `--noomega` comparison fit.
