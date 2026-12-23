# 478 CPU tiny-model guard: pre-registration (w491, written 12-22, before any KL was read)

## Set-up
- Encoder: ktquant root 3 (`c6af85c`) built for CPU (this folder), recipe: `--scaled-hessian --hout --sigma 0.005` (attention q/k/v) `/ 0.025` (rest), `--psp-mode 2`, refit on, tile CD 3 on attention q, swj on gate / up (gated model only). `--block-order auto` does nothing below width 5120.
- Models: `EleutherAI/pythia-14m` (6 layers, 128 wide, GELU MLP) and `JackFram/llama-68m` (2 layers, 768 wide, SiLU gated MLP; chosen over Pythia-70M because swj needs a gated MLP). All trunk linears quantised; embedding, norms and head as shipped.
- Text: `NeelNanda/pile-10k`, documents of >= 512 tokens, first 512 tokens. Calibration (H_in, H_out, swj rows) and evaluation documents disjoint. >= 64k scored positions (every position: plain documents). H_out = sum of squared output gradients of -log p(token sampled from the model) on the calibration documents.
- KL(original || quantised) per position, mean per document.
- Rates K 2.5 and K 4. 16 seeds an arm where CPU allows (the seed count actually run is reported per arm).
- dKL of an arm = mean over seeds of the arm's KL / mean over seeds of base KL - 1. Interval: 2 standard errors from the seed spread (and a document bootstrap shown beside it).

## Known answers (sign: + = the change makes KL worse)
| change against the recipe | 2B (Qwen3.5-2B, K 2.5) | 27B | counts as |
|---|---|---|---|
| swj off | +6.3 to +6.8 % (#436, w464 library) | +8 % (#104 am. 1: swj 0.924 / 0.921) | known bad >= 2 % |
| one-sided, no H_out | +4.3 % (w436, one seed) | +5.5 % [4.0, 6.9] (w438); PB12 +6.1 % (#298 P1b) | known bad >= 2 % |
| scaled Hessian off | not read | +2.1 % [1.7, 2.7] (#298 P1b) | known bad >= 2 % |
| psp off | not read | +1.9 % [0.8, 3.0] jc228, +2.4 % [1.4, 3.5] public (#304); #382 reads inconclusive | known bad, about 2 % |
| scale refit off | -1.2 to -1.3 % (#446 / #453) | -0.8 % [-0.9, -0.7] (#298 P1a), -0.7 to -1.2 % (#453) | **known good** |
| swj gate beta 0.5 | -1.76 % [-1.88, -1.61] (#446) | -1.17 % [-1.45, -0.87] | **known good** |
| swj gate beta 1.5 | -2.75 % [-3.08, -2.37] | +0.98 % [0.33, 1.62] | models disagree: which does it follow? |
| swj gate beta 2.0 | -1.95 % [-2.35, -1.54] | +4.30 % [3.44, 5.12] | models disagree |
| damping x4, x1/4 | not read (w482 running) | no effect seen (#92, #298: within about 1 %) | information only |

## Broken or clearly worse variants (all should be caught)
1. Wrong permutation: source patch, the encoder's tile order (ring position to row / column) has two positions swapped; the decoder reads the standard order.
2. H_out swapped between layers (each tensor gets the same-named tensor's H_out of another layer).
3. Output scales 5 % too large (svh x 1.05, post-encode).
4. Reduced search: psp corridor of 8 members, 1 round. (Expected effect small: it sits between psp and no psp. Reported separately, not counted against the guard if its true effect is under 2 %.)

## Rules
- **Reject** an idea when dKL - 2 SE > 0 and dKL > T. T is chosen after the reads as the smallest value that keeps every known-good change; T = +0.5 % is the starting value and both are reported.
- **Pass** = right sign for every known effect >= 2 % (swj off, no H_out, scaled H off, psp off), no known-good change rejected, broken variants 1 to 3 caught, on each model separately (swj rows: gated model only).
- If only the broken variants pass, the verdict is "bug catcher only".
- Report for every arm: dKL, 2 SE, seed SD, and the smallest change resolved at 2 sigma for 8, 16, 32 seeds.
