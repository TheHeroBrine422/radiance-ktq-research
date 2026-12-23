# w491: CPU-only tiny-model KL guard for encoder ideas (INDEX #478) - FINAL

**Headline (12-22 ~10:30 PM CT): crash test only. Neither tiny model is usable as a reject-only filter.** Both reject scale refit off, a known improvement of about 1 % on the 27B and 2B: Pythia-14M +3.2 / +1.4 % (K 2.5 / 4), llama-68m +0.68 +- 0.09 % (K 2.5, 15 of 15 seeds). llama-68m also misses a known-bad change: swj off (27B +8 %) reads +0.27 %, under the threshold. Both catch broken encoders reliably. The queue is stopped; no GPU used, nothing pushed.

## Use it as a crash test only
- **Pythia-14M, K 4, 2 seeds; fail if dKL > 5 % and dKL - 2 SE > 0.** About 10 core-minutes. Broken variants (wrong tile order, swapped H_out, scales x 1.05: +58 % and up) were rejected in every 2-seed draw; the refit and damping arms in none.
- A pass means "not broken". It says nothing about whether an idea is good or slightly bad.
- The 5 % threshold was chosen after seeing the data; it is not a PREREG rule.
- **A patch cannot be tested on** the fp16 trellis search (`qtf2`), psp's corridor (`cpspd`) or sparse pass (`cpsp_sparse`), or tile CD's vote (`cd2_decide`): CPU rewrites. Exact psp, K >= 5 and C9 are not built. On Pythia, swj, tile CD and the block order never run.
- No `tinyguard` command and no funnel proposal: the brief asks for them only on a pass.

## llama-68m read-out (K 2.5; 101 of the planned 160 jobs, K 4 not read)
Read by PREREG.md's rule. Round 1 is seeds 1-8 (`readout-llama-round1.md`); the table is all results at the stop (`readout-llama-all.md`), which gives the same verdict. dKL +- 2 SE paired by seed. Base KL 0.165 nats, seed SD 0.6 %.

| arm | seeds | dKL % | known on 27B / 2B | reads as |
|---|---|---|---|---|
| swj gate beta 0.5 | 15 | -0.35 +- 0.05 | -1.2 / -1.8 | right: good, not rejected |
| **swj off** | 15 | **+0.27 +- 0.06** | +8 / +6.5 | **MISSED** (right sign, under T) |
| **scale refit off** | 15 | **+0.68 +- 0.09** | -0.8 / -1.2 | **FALSE REJECT** at T 0.5 % |
| swj gate beta 1.5 | 15 | +0.74 +- 0.14 | +1.0 / -2.8 | follows the 27B |
| swj gate beta 2.0 | 15 | +2.22 +- 0.19 | +4.3 / -2.0 | follows the 27B |
| psp 8 members, 1 round | 8 | +2.5 +- 0.8 | unknown | rejected |
| psp off | 15 | +3.0 +- 0.6 | +2 | caught |
| scaled Hessian off | 15 | +4.8 +- 0.7 | +2.1 | caught |
| no H_out | 15 | +13.9 +- 0.8 | +5.5 / +4.3 | caught |
| scales x 1.05 (broken) | 15 | +18.3 +- 0.6 | - | caught |
| H_out swapped (broken) | 8 | +21.0 +- 0.7 | - | caught |
| wrong tile order (broken) | 8 | +128 +- 5 | - | caught |

- **Verdict: FAIL** at T = 0.5 % (refit off rejected, swj off not) and at the fitted T (0.68-0.73 %: swj off still not rejected).
- **Closer to the 27B than Pythia, but not enough:** less noise, smaller inflation, and all three swj strengths point the 27B's way. The refit sign is still wrong and swj itself is worth almost nothing here. Cause of both unverified.
- **Too expensive for a crash test:** about 44 core-minutes per encode plus 2-8 minutes of KL reading, against 5 for Pythia.
- Thor restarted during the evening and the queue was running again with 16 workers; finished results were kept.

## Pythia-14M read-out (16 seeds an arm, 320 of 320 jobs, 65k positions)
dKL against base at the same seeds (ratio of means), +- 2 SE of the per-seed ratios. Sign + = worse.

| arm | K 2.5 | K 4 | known on 27B / 2B | reads as |
|---|---|---|---|---|
| damping x4 | +0.4 +- 1.9 | -0.1 +- 1.1 | none seen | not rejected |
| damping x1/4 | +0.9 +- 1.9 | +0.2 +- 1.3 | none seen | not rejected |
| **scale refit off** | **+3.2 +- 0.5** | **+1.4 +- 0.4** | **-0.8 / -1.2** | **FALSE REJECT** at T 0.5 % |
| scaled Hessian off | +4.4 +- 2.2 | +6.3 +- 1.2 | +2.1 | caught |
| psp 8 members, 1 round (broken #4, not counted) | +4.5 +- 2.3 | +3.4 +- 1.0 | unknown, expected small | rejected |
| psp off | +7.4 +- 2.1 | +8.1 +- 1.2 | +2 | caught |
| no H_out | +21.7 +- 2.9 | +25.1 +- 2.4 | +5.5 / +4.3 | caught |
| scales x 1.05 (broken) | +30 +- 1.4 | +170 +- 4 | - | caught |
| H_out swapped between layers (broken) | +46 +- 5 | +58 +- 6 | - | caught |
| wrong tile order (broken, source patch) | +105 +- 6 | +925 +- 47 | - | caught |

swj and its gate strengths cannot be tested on Pythia (no gated MLP); they wait for llama.

**Seed noise.** Base: seed SD 2.74 % at K 2.5 (KL 0.829 nats), 1.44 % at K 4 (0.098). Pairing by seed gains nothing for re-encoded arms (correlation with base over seeds -0.4 to +0.4: the codes diverge), except scale refit off (+0.97 / +0.88, same codes) and post-encode variants. Smallest difference resolved at 2 SE between two arms: about 3 / 2 / 1.5 % (n 8 / 16 / 32) at K 2.5 and 1.8 / 1.3 / 0.9 % at K 4.

**How many seeds for a safe reject** (share of 4,000 draws of n seeds that reject; full table `readout-pythia.md`):
- K 4, T 2 % (grid value chosen after the reads): n = 4 rejects the false-reject case 9 % of the time, n = 8 2 %, n = 16 0 %; psp off, scaled Hessian off and no H_out are caught in 100 % from n = 4. This is the best-looking point on this data, and it is post hoc with one known-good change behind it: do not rely on it.
- K 4, T 0.5 %: a neutral change (damping) is rejected 2-16 % of the time from n = 4; base against itself 1-4 %. Refit off is rejected in 100 % from n = 4.
- K 2.5 is worse on every count. Use K 4 if at all.

**Why it is not a reject-only filter:** noise is not the problem (8 seeds are enough), the sign of small effects is. Refit lowers the encoder's own error (without it the input proxy is 1.5-1.8 % worse on all 24 tensors) and Pythia's KL follows the proxy; the 27B's KL does not. The model sits at 0.1-0.8 nats, far outside the 27B's regime (0.04). Only one known-good change is testable here, so the false-reject rate for good ideas in general is unmeasured.

**Cost** (thor, shared): about 4.2 core-minutes per psp=fast encode + 0.7 for the KL read; 4 seeds = 20 core-minutes per idea at one rate (about 48 ideas an hour on 16 cores).

The brief's `tinyguard` command and funnel proposal are not written: they were for a pass. llama-68m decides whether that changes.

## 1. Encoder on the CPU (done: pass)
- ktquant root 3 (`c6af85c`) `exl3v3_tool` is compiled **unedited** as a CPU program: a small HIP shim runs the barrier-free kernels (rotation, damping, scaled Hessian, LDLQ, H_out, refit, swj) as loops, with its own GEMM and Cholesky.
- **Replaced in `engine.cpp`, so a patch to these is NOT exercised:** the fp16 trellis search (`qtf2`), psp's corridor (`cpspd`) and sparse pass (`cpsp_sparse`), tile CD's vote (`cd2_decide`). Exact psp (`--psp-mode 0/1`, and K 5 and up) and C9 are not built.
- Default arithmetic: int16 search + float32 sparse psp (5x faster). `HOSTCPU_HALF=1`: the card's fp16 rounding.
- Check on real 27B `layers.3.self_attn.k_proj` (1024 x 5120, K 2.5, psp=fast, stored w438 encodes), tool's record error:

| encoder | record error | against card seed 0 |
|---|---|---|
| card, seed 0 / seed 1 | 0.0054568 / 0.0054549 | - / -0.03 % |
| CPU, fp16 form | 0.0054562 | -0.01 % |
| CPU, int16 form (used) | 0.0054568 | +0.001 % |

- fp16 form: codes bit-exact with the card on the first LDLQ row block (64 of 64 tiles), 87 % on the next, then identity decays as BLAS rounding feeds forward. The global scale agrees to 6 digits.

## 2. Set-up (`experiments/478-cpu-tiny-guard/PREREG.md`, committed `7f1971b9c` before any KL)
- Pythia-14M and llama-68m (768 wide, gated MLP; taken over Pythia-70M so that swj can be tested). pile-10k, 128 evaluation documents x 512 tokens = 65k positions, 384 other documents for calibration.
- K 2.5 and 4, 16 seeds (llama: 8 first). The original weights read KL 0.0 against the teacher.
- Correction to the brief's list: scale refit **off** is a known improvement (27B -0.8 %, 2B -1.2 %), so it is a known-good change.

## Draft tracker text (for the lead)
**INDEX #478:** w491 CPU tiny-model KL guard | evaluation / autoresearch | none | **done 12-22: crash test only.** ktquant root 3 built for CPU (record error within 0.001 % of the card on a 27B tensor). Pythia-14M (16 seeds, K 2.5 / 4) and llama-68m (up to 15 seeds, K 2.5): broken variants all caught (+18 to +925 %); both reject scale refit off, known -1 % (+3.2 / +1.4 %, +0.68 %); llama misses swj off (+0.27 %). Not a reject-only filter. Tile-search kernels are CPU rewrites, not testable.

**LOG 12-22:** #478 / w491 final. Neither tiny model passes PREREG: refit off reads as a loss on both (Pythia +3.17 / +1.44 %, llama +0.68 +- 0.09 %; 27B -0.8, 2B -1.2), llama reads swj off at +0.27 % (27B +8). llama follows the 27B on swj gate beta 0.5 / 1.5 / 2.0. Use: crash test only (Pythia-14M K 4, 2 seeds, fail above 5 %, threshold chosen after the data, about 10 core-minutes). Data `data/cpu-tiny-guard-478/`, code `experiments/478-cpu-tiny-guard/`.

No reroute notice seen.
