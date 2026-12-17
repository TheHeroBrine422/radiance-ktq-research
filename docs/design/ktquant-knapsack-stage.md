# Our allocation search as a ktquant stage (design, w397, 12-17; INDEX #386)

**Status:** design only, nothing built. It follows the user's 12-14 "allocation search loop" in [`v4.md`](v4.md) (the boxed paragraph near
the top) and keeps it as the contract. Reviewed by the lead before any code. ktquant reference: main `23492b0` (Go `internal/` is
identical in the `/tmp/kqm` checkout at `78ba0b6`: the 13 newer commits touch `native/` only).

**In one paragraph:** KTQ-V1's allocation was a fitted price model → exact knapsack → ~5,000-eval streaming search → held-out final pick,
at roughly 400–500 card-h for 16 sizes. Two parts of it mattered: **per-tensor shape** (uniform is +13–25 % KL against the searched pick)
and **prices measured as whole-model KL**, not proxy error (proxy prices are 24–27 % worse than the searched pick). Much of the rest was
dead weight or noise. ktquant already has the solver side (exact DP, per-tensor units, int8 and GDN a / b units, warm-start bands). It has
no KL-measured price. Proposal: a **`ktquant price` subcommand plugin**. It reads designed band-level ±½ K probe mixes on a fit-pool
golden, fits the w364 price model, and writes an ordinary `sensitivity.json` holding trust-region candidates. ktquant's own `solve` /
`tiers` take it from there. The plugin repeats this for 2–3 rounds. Estimated cost: ~25–35 card-h of allocation work for a 27B ladder.
The first version is checked against shipped 2.50 / 3.00 at the same trunk bytes.

## 1. What KTQ-V1's allocation search was, step by step

| step | what it did | shown to matter? |
|---|---|---|
| **Menu** | every trunk tensor (336 units, gate / up stacked) encoded at every ⅛-K level of the 49-level ladder (~37 min a level a card with H_out, ~30 card-h, plus swj); 62 R16 head donors; embeddings as options | the ⅛ grid matters: snapping the shipped pick to ¼ costs +3.2 / +0.9 / +4.3 % (#297 A1); a finer-than-⅛ grid is within 0.16 % of continuous (#224) |
| **Price source** | `kfit2` → `kfit3` / M1m: proxy error × family factor × a **depth-compounding** term, fitted to measured mixes. #169 used 84 calibration mixes (uniform levels + group × depth half swaps). #173-03 added 88 A8 rows; ~170 scores, ~5 card-h | **Measured KL beats proxy:** the proxy ranks K steps of one tensor perfectly but not tensors or depths against each other (#273: search moves ρ 0.27). A proxy-only knapsack (f2s) is **+24–27 %** vs the searched pick (#313). The fitted model over-predicts the reallocation gain 3–7× (#173-03: predicted −47 % / −40 %, measured −6 % [−18, +3] / −17 % [−23, −11] at 2.5 / 4.0). The search's own `pred_logr` ranks moves below random (#346, Spearman −0.21) |
| **Knapsack** | exact DP over 1 MiB byte buckets, layer by layer, exact for kfit2's compounding (#69); measured bytes; Lagrangian MCKP was dropped (#12: exact only on hull points, lands below the target) | needed but simple; interactions are tiny (#173-03: pooled ρ −0.022; w364: interaction terms worse out of sample) → an additive per-unit price is enough |
| **Search (#183)** | streaming local search per size: model-proposed moves (solve / partial / pair / block / Thompson / explore), each read on a rotating slice with sequential early stop, accept on a paired per-document statistic, kfit3 refits; 4,933 results, ~48 h on ds8's 8 cards + part of box2 | **Half real, half noise.** It gained −5.6 % [−7.0, −4.0] over its knapsack starts (#172, earlier run). Winner's curse (#353): only ≈ 50 % of an accepted move's gain is real at 2.0–2.75 and ≈ 6 % at 3.0–3.25; per-move noise ≈ 2.3 % log KL. Single-tensor swaps cannot be read (#14) |
| **Final pick (#203)** | top candidates per size re-read on fresh slices (phase 1: 130 on s195c2–c5; phase 2: 99 on golden-final750), trim rule + guards | small: the trim changed 11 / 16 picks, all CI ties, −0.11 % mean |
| **Size rules** | trunk + head priced in file bytes; embedding moved to bf16 host RAM and not counted (V1.1); GDN a / b on a fixed per-size rule (T4 ≤ 5.0); prefill / decode λ dropped (user 11-14: A8 makes prefill flat, decode moves 0.5–4 % at a fixed size) | VRAM ≈ bytes for dense trellis. MoE needs a read-bytes column (#319) |
| **Verification** | the frozen picks read on ver4 / final750 / verify traces; later every candidate is judged on F2-CX A (decides), F2-XC A (confirms) and LC-A (tail guard), half B for finals only | the rules hold; the cost is noise. A paired read resolves ~1.5 % at ~100k positions |

**Dead weight or failed:** RCO (#375, LOG calls it #374: the gradient SNR is ~0.46 a step at our budget; it does not beat uniform K3 in
30 steps and the picks random-walk), kfit's compounding as a global allocator, gradient-boosting / black-box surrogates (#18), the
reranker (#187 null, #20), elite pool / crossover (#188, built, never deployed), the alternative allocators (#193), noise-injection
calibration (#15), Shapley interactions (#16), fitted-price global re-solves (#342: +6 … +75 %), standalone f2s (#313). Global re-solves
exploit model error; **every model-driven step needs a trust region and a confirm read.**

**Cost of the V1 search (estimate, not logged as one number):** the #183 evals were 164 s (early-stopped) to 259 s (full) each.
4,933 of them on ~8 cards for ~48 h comes to ≈ 330–400 card-h. Add the final-pick phases (~230 reads on large slices) and the
calibration rows (~5 card-h): **≈ 400–500 card-h for 16 sizes**. The ladder is not included. The T2 budget is ≤ 50 card-h for a whole
27B ladder.

**What the shipped maps look like (read-only probe, this note).** Data: `rad-local/workers/out/w397-data/mapshape.{py,txt}` on
`data/w354/maps/`. Every number below is an SD in bits, weighted by numel.

| size | SD of K | after family means | after family × depth quartile (36 groups) | family × octile (72) | one K per layer (64) |
|---|---|---|---|---|---|
| 2.00 | 0.446 | 0.420 | 0.247 | 0.206 | 0.267 |
| 2.50 | 0.462 | 0.440 | 0.256 | 0.223 | 0.260 |
| 3.00 | 0.494 | 0.476 | 0.258 | 0.227 | 0.252 |
| 4.00 | 0.486 | 0.462 | 0.264 | 0.233 | 0.262 |

- Family × depth explains ~70 % of the variance. Per-family means explain almost none of it, which agrees with A1: family offsets only
  are +15 %.
- Within a layer K varies by ~0.26 bit, so **one K per layer (ktquant's default unit) cannot represent the shipped shape**.
- The shape (K minus the per-size family mean) correlates **0.97–0.99 between neighbouring sizes**. A shared shape plus family offsets
  leaves 0.05–0.12 bit. This agrees with A1 shift2 (≤ 1.01 on 3 / 3 pools), so prices fitted at one or two sizes can serve the others.
- The remaining ~0.25 bit inside bands is either real per-tensor price (w364: unit residual τ ≈ the typical price; the gradient price g2
  carries part of it) or search noise (#353). Nobody has read which. Gate 0 in §3 reads it.

## 2. What ktquant has for the same job, and the gap

| ktquant (23492b0) | what it is | vs ours |
|---|---|---|
| `sensitivity` | aggregates `KTQUANT_REPORT` `proxy_err` per (layer, role) unit, with hand `--role-weights`, `--late-from / --late-mult`, `--global-k-mult`. Sizes are estimated as `params·(K+0.04)/8` | the price is f2s-like (proxy) → the #313 failure mode (it moves bits out of late layers). Sizes are estimates, not record bytes |
| `solve` (`internal/dp`) | exact DP when the size GCD fits ≤ 4,096 bins (`MaxBudgetBins`), otherwise a 1-byte Lagrangian plus a marginal slack fill; dominated-candidate pruning; floors (`--early-layers 4 --early-floor 4.0` by default) | good enough for a convex price. With 336 per-tensor units the Lagrangian path will run: fine on a convex (linear + quadratic) model. **The early floor must be off**: the shipped 2.50 has layer-0 gate_up at K1.25 |
| per-tensor / sub-layer units, int8 units (`--int8`, group merge), GDN a / b units (`--gdn-ab-*`, pooled #350 price) | the unit machinery we need | ready |
| `--interpolate-step` | log-linear error interpolation between anchors (needs error > 0) | not for KL prices: our errors are additive Δlog KL. The stage writes its own ⅛-grid candidates |
| `tiers`, `band` | batch-solve release tiers from one sensitivity file; warm-start shift of a source map to other sizes (radius, ⅛ step) | `band` is our shift2. Reuse it for non-anchor sizes |
| `--search-plugin` | one-shot stdin `SearchRequest` → stdout allocation; core checks floors and budget | no model access, no GPU, no restart: wrong shape for a measuring stage. Unchanged |
| subcommand plugins (`ktquant <name>`) | argv + stdio passthrough; `ktquant vjp` (w395, `wip/w395-vjp`, not pushed) is one | **the right shape**. `vjp` already has student mode: level dirs, int8-exact decode, per-linear swaps; `GoldenKL` on a golden with gen masks; logits bitwise = qad220 |
| encoder | rungs carry C9 and swj (`swj_acts`, per gate_up at encode time from fixed bf16 MLP-input rows) | a probe mix is a pure record copy (no per-mix swj, which cost 33 of the 38.5 min a mix in w364) |

**The gap:** (1) no KL-measured price; ktquant never reads a model. (2) No golden / gen-mask / paired-read / bootstrap tooling in ktquant
(vjp has golden + KL; the paired statistics live in our `tools/mix/paired.py`, `tools/search/abreport.py`, `anakl382a.py`). (3) vjp reads
our trainer level-dir layout, not ktquant's `.rad`. w396's `rad2trunk382a.py` extracts a ktquant level into it, verified to proxy
1.0000–1.0004. (4) Sizes must be record bytes. (5) No trust-region or confirm step around a solve.

## 3. Proposal: a measured-price stage

### Shape: `ktquant price`, a subcommand plugin (Python, on vjp's library)
Contract: inputs come from files, outputs go to files, `ktquant solve` stays the solver. The core keeps zero dependencies (no PyTorch in Go).

```
ktquant price init   --model M --rungs DIR --golden G --center uniform:2.5 | recipe.json --units tensor --bands fam×depth4 --out ST
ktquant price design ST            # band-level ±½ probe mixes, byte-balanced (+ held-out mixes), written as recipes
ktquant price read   ST --gpus 0,1 # student reads of every pending mix on G (restartable: one .part → rename per mix)
ktquant price fit    ST            # w364 model → ST/round<r>/sensitivity.json (+ report.md: band prices, held-out check)
ktquant solve --sensitivity ST/round<r>/sensitivity.json --target-gib … --early-layers 0 --out ST/round<r>/pick.json
ktquant price confirm ST --pick ST/round<r>/pick.json --golden G2   # paired read vs the round's center on a second fit-pool slice
ktquant price next   ST            # accept → re-center on the pick; reject → stop and keep the center
```

- **Units:** every trunk tensor (gate / up stacked) is a `unit` entry, so recipes need no core change. GDN a / b keep their pooled-price
  units. The head stays at the tier's `head_bits` in v0 (head pricing comes later).
- **Bands:** family × depth quartile, 24 for the 27B as in w364 (36 with attention by depth). Octiles leave 0.21–0.23 bit instead of
  0.25–0.26 and need ~2× the mixes: not worth it in v0.
- **Design (w364, reused as is):** about 26 band-level Rademacher mixes, byte-balanced (|Δbits| ≤ 0.1 %, D-optimal exchange), plus 4–5
  held-out mixes. Every unit moves ±½ K from the center, so every probe is a copy of existing ½-grid rung records. The optional
  within-band mixes (W01–06) identify the gradient calibration.
- **Reads:** vjp student `GoldenKL` on scored rows (gen mask), bf16 KV. One model load per round; units are swapped in memory between
  mixes. This is the trainer's a8-int8 forward, which reads 2–3 % above served; that is fine for paired ratios. w364 measured ~5.5 min
  a read on a 149-doc slice, so ~3 card-h a round of ~30 mixes. The served path (`rad-convert` reuse-only `.rad` → radiance `--kld-out`
  → masked per-doc sums) stays an option for arches vjp lacks (MoE / DS4.1-F) at ~+3 min and ~17 GB of disk a mix.
- **Fit (`fit364.py` ported):** y_m = log(ΣKL_mix / ΣKL_center) = c0 + λ·bits + Σ_i Δ_mi β_i, with β_i = a_band + b_fam·g_i + u_i.
  Noise is the joint document-bootstrap covariance; hyperparameters are marginalized exactly (MCMC on 4 hyperparameters). g_i is the
  optional second-order gradient price from a vjp price pass on the center (w354: ~2.6 card-h on a pair per size). It raised held-out
  R² from 0.61 (band only) to 0.82 (#354). Without a backward pass for an arch, the stage runs band-only.
- **sensitivity.json:** per unit, candidates on the ⅛ grid **inside the trust region** (center ± ½ in v0). error = β̂_i·(K − K_c) +
  κ·(K − K_c)² plus a per-unit constant that keeps it > 0; the DP is invariant to per-unit constants. κ comes from c0 (+0.23 log KL for
  ±½ on every unit, w364). `size_bytes` = record bytes (`numel·K/8 + 2·(rows + cols)`, as `gdnab` does), and `metric: "dlogkl"`. No
  `--interpolate-step`.
- **Confirm and rotation:** each round's pick is read once against its center on a fresh fit / search-pool slice. Accept if the paired
  per-document HL ratio has its CI upper < 1, else stop. Slices rotate per round, and the ledger gets every golden. F2-CX A / F2-XC A /
  LC-A are touched only for the final judge.
- **Other sizes:** fit at 1–2 anchor sizes. The other tiers use `ktquant band` (shift by family offsets) from the nearest anchor's
  pick, plus one confirm read each.
- **Step (3) of the user's loop** (batched single-tensor moves proposed by the model + f2s + residuals, confirmed on a second slice) is
  v1, not v0. #353 says single moves need more documents per read than a band probe.

### Options where the choice is not obvious

| choice | default | alternative and trade-off |
|---|---|---|
| plugin vs native | subcommand plugin on vjp | native Go stage: no PyTorch, but a reader would have to be written again (radiance subprocess + `.rad` per mix) and the core would grow GPU orchestration |
| read path | vjp student (in-memory swaps) | radiance served reads: exactly what ships and any arch radiance runs; costs a `.rad` per mix (CPU minutes, disk). Used for confirm / judge either way |
| price model | band + g2 | band only: no backward, works on any arch, R² 0.61 vs 0.82; may stall short of the per-tensor shape (Gate 0 decides) |
| center | uniform K at the size | ktquant's proxy DP (f2s-like). #313 says it is worse than uniform on the 27B: don't, unless one read shows otherwise on a new arch |
| trust region | ±½ K, 2–3 rounds | ±1 K at the extreme bands (fewer rounds, more model error); w364 suggests it for small-gain rounds |

### Recommended minimal first version (v0) and how to verify it on the 27B
1. **Gate 0 (before any code, ~3 card-h):** the shipped 2.50 map smoothed to its 36 family × depth-quartile means, byte-exact
   (snapped to ⅛, re-balanced). Encode it, then read it on a fit-pool slice paired against a same-path re-encode of the shipped map.
   This bounds what a band-level price can reach. If smoothing costs ≤ ~2 %, v0 can be band-led. If it costs more, g2 or the v1 local
   step is required to reach the quality class.
2. **v0 = steps (1)–(2) of the loop.** Start from uniform K2.5 and K3 (½-grid rungs; ktquant ladder K1–5 at ½ ≈ 9 levels). Run 24 bands
   + g2 for 2–3 rounds of ~30 probes, with a ±½ trust region, `solve --early-layers 0`, a confirm per round, then a final ⅛-grid encode
   via direct-native.
3. **Judge (pre-registered, read once):** at the shipped trunk bytes (2.50: 7,628,883,520 B; 3.00 likewise), with the head, embedding
   and a / b as shipped, read three arms on F2-CX A (decides), F2-XC A (confirms) and LC-A (guard): **v0 pick**, **shipped map
   re-encoded on the same ktquant path** (this controls for encode path and seed: the re-encode spread is ±3 %, w367 / w396), and
   **uniform** at equal bytes. Proposed bar for "the shipped quality class": v0 / re-encoded-shipped HL CI upper ≤ 1.03 on both F2
   pools, and ≥ ~75 % of the uniform → shipped gap closed (the gap is ~13 % at 2.50, A1, and 12.5 % at 3.00, w385). The lead or user
   sets the bar before the read. Every outcome gets reported with its label.
4. **Data:** probe and confirm slices come from calib fit + search (or train214-style pools: not F2, not verify, not public), recorded in
   the ledger. No training, so the context-length rule does not apply. Allocation is not attention-path-specific, so one LC-A read
   suffices.

**Cost per model (27B, estimate):** golden on the fit-pool slices < 1 card-h. g2 passes ~2.6 card-h × 2 anchors. Rounds ~3 card-h ×
3 × 2 anchors ≈ 18. Confirms ~0.2 each. Final encodes ~1 card-h a tier. **≈ 25–35 card-h**, against ~400–500 for V1's search, not
counting the rung ladder (shared with Stage 1). Wall time: ~1 day on 4 R9700.

## 4. Effort and PR plan (small, opt-in PRs to keptn's ktquant; our `hero/*` branches, each PR text shown to the user first)

| # | PR | size | depends on |
|---|---|---|---|
| P0 | **vjp** itself (w395's branch, already built) | as built | — |
| P1 | `sensitivity` / `solve`: candidates may carry exact `size_bytes` and a `metric` that `solve` passes through; doc `docs/measured-prices.md` (error = Δlog KL, additive, no `--interpolate-step`, early floor off). Probably docs + one validation check; Go only | S (≤ 1 day) | — |
| P2 | `ktquant price` plugin skeleton: state dir, `init` / `design` (port mkdesign364), `.rad` → level-dir extraction (port rad2trunk382a) or a vjp `.rad` loader; CPU tests on the tiny model | M (2–3 days) | P0 |
| P3 | `read` (vjp `GoldenKL`, in-memory swaps, restartable) + paired per-doc statistics (port paired.py / anakl) | M (2–3 days) | P2 |
| P4 | `fit` (port fit364 + the analytic marginalization; numpy only) → sensitivity.json; `confirm` / `next` | M (2–3 days) | P3 |
| P5 | optional g2 price pass as a vjp collector (port of w354's price pass) | M | P0 |
| P6 (v1) | batched local moves + second-slice confirm (the user's loop step 3) | M–L | after v0's verdict |

**Effort:** v0 (P1–P4) ≈ 1.5–2 worker-weeks of Sonnet-high-class build and test, plus ~35–50 card-h for Gate 0, the 27B v0 run and the
judge. Order: Gate 0 → P1 / P2 in parallel → P3 → P4 → 27B v0 → judge → then P5 / P6 depending on the gap.

## Open points for the lead
- The quality-class bar in §3 step 3 is a proposal.
- Gate 0 needs ~3 card-h and an encode of a non-shipped map.
- vjp (P0) is unmerged and reads our level-dir layout: either a `.rad` loader in vjp or the extraction step.
- ktquant's default `--early-layers 4 --early-floor 4.0` contradicts the measured 27B shape. That is worth raising with keptn
  separately; it is his default.
- The ⅛-grid final pick is chosen by the model between ½-grid probes: interpolation. The confirm read covers it, but nobody has measured
  whether the round-to-round step on ⅛ beats ¼.
