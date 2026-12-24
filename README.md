# radiance-ktq-research

# Migrated to https://git.radiance.stilldeadco.de/ktquant/ktq-research

---

### Original README

Research, tools and data behind **KTQ** (Knapsack Trellis Quant) for [radiance](https://codeberg.org/StillDeadcode/radiance).
A KTQ model is made of trellis-coded weights, with a bit width chosen separately for each tensor. That choice comes
from a sensitivity model and an exact knapsack solve, refined by a KLD-driven search, with optional quantization-aware
distillation (QAD) on top. It began as our entry in the radiance quantization challenge (Qwen3.8-27B). The goal now is a format
and pipeline that quantize many models well at a reasonable cost.

The runtime (kernels and arch plugins) lives in **[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq)**, keptn's
out-of-tree repo. This repo is the research side: quantizer, allocation and search, evaluation, experiments and their data.

## Where to find the quants

- **[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq)** (Codeberg): the KTQ out-of-tree plugins for radiance
  (`ktqi` kernels, dense + MoE arch plugins) needed to run KTQ quants. Start here.
- **[keptn's models on Hugging Face](https://huggingface.co/keptn/models)**: KTQ quants of other models.
- **Our Qwen3.8-27B releases (Hugging Face):**
  - [**KTQ-V1** (formerly EXL3-V3)](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad): 16 sizes, 1.5–7.0 bpw.
    The QAD-healed **KTQ-V1.1** files (formerly V3.1; 2.00–4.00) are in its `v3.1-qad/` folder.
  - [EXL3-V2](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v2-rad): 16 sizes, 1.5–9.0 bpw.
  - [EXL3-V1](https://huggingface.co/Hero422/qwen3.8-27b-exl3-turboderp-ladder): our port of turboderp's EXL3 ladder.

## Versions

| name | what | status |
|---|---|---|
| EXL3-V1 | turboderp's EXL3 ladder, ported to radiance | released 10-30 |
| EXL3-V2 | mixed-K EXL3: integer K per tensor, f16 activations | released 11-01 |
| **KTQ-V1** (formerly EXL3-V3) | int8 compute, one integer "mad" codebook, fractional K (⅛-bit steps), TP2 / TP4, vision tower + DFlash2 drafter in the file | released 11-20 |
| KTQ-V1 + QAD (V1.1) | the same codes, with scales retrained by QAD against bf16 | released 12-02 (2.00–4.00) |
| **KTQ-V2** | the next format: three tiers, any model, dense + MoE | in research ([`docs/design/v4.md`](docs/design/v4.md)) |

## KTQ-V1 results (Qwen3.8-27B)

**Source:** the challenge [leaderboard](https://radiance.stilldeadco.de/leaderboard/#cat=all&m=kld_mean) (private corpus,
updated 2026-11-21; snapshot `tools/search/lb/results-2026-12-06.json`). bpw = language-model bytes × 8 / 26,895,998,464. The
vision tower and the drafter ride in the file but aren't counted.

**Reference columns:**
- IQR-V4 and EXL3-V2 are interpolated (log-KLD, linear in bpw) along their own board entries to the same size.
- IQR-V4 starts at 2.47 bpw, so the smallest sizes have no IQR-V4 comparison.

| size | bpw | KLD | top-1 | IQR-V4 at the same size | EXL3-V2 at the same size |
|---|---|---|---|---|---|
| 1.50 | 1.496 | **0.2338** | 82.5% | — | 0.505 (−54%) |
| 1.75 | 1.746 | **0.1390** | 86.4% | — | 0.289 (−52%) |
| 2.00 | 1.996 | **0.0934** | 89.1% | — | 0.161 (−42%) |
| 2.50 | 2.496 | **0.0448** | 92.5% | 0.0587 (**−24%**) | 0.0660 (−32%) |
| 2.75 | 2.740 | **0.0320** | 93.7% | 0.0395 (**−19%**) | 0.0453 (−29%) |
| 3.00 | 2.996 | **0.0223** | 94.7% | 0.0277 (**−20%**) | 0.0306 (−27%) |
| 3.25 | 3.246 | **0.0162** | 95.5% | 0.0200 (**−19%**) | 0.0229 (−29%) |
| 3.50 | 3.496 | **0.0117** | 96.2% | 0.0144 (**−19%**) | 0.0171 (−31%) |
| 3.75 | 3.746 | **0.00866** | 96.7% | 0.0100 (**−13%**) | 0.0119 (−27%) |
| 4.00 | 3.996 | **0.00629** | 97.2% | 0.00750 (**−16%**) | 0.00826 (−24%) |
| 4.50 | 4.496 | **0.00352** | 97.9% | 0.00432 (**−19%**) | 0.00480 (−27%) |
| 5.00 | 4.996 | **0.00204** | 98.4% | 0.00241 (**−15%**) | 0.00256 (−20%) |
| 5.50 | 5.496 | **0.00127** | 98.8% | 0.00148 (**−14%**) | 0.00152 (−17%) |
| 6.00 | 5.996 | **0.000827** | 99.0% | 0.00105 (**−21%**) | 0.000899 (−8%) |
| 6.50 | 6.496 | **0.000641** | 99.1% | 0.000795 (**−19%**) | 0.000600 (+7%) |
| 7.00 | 6.996 | **0.000567** | 99.2% | 0.000666 (**−15%**) | 0.000450 (+26%) |

**How it compares:**
- **Against IQR-V4:** KTQ-V1 is 13–24% lower KLD at every size where both exist.
- **Against EXL3-V2:** KTQ-V1 is lower up to 6.0 bpw. At 6.5–7.0, V2's f16 activations win, since int8 compute sets a floor
  there.
- **Speed:** int8 compute roughly doubles prefill over V2, and the mad codebook cuts dequant cost in decode.

### KTQ-V1.1 (KTQ-V1 + QAD; formerly V3.1)

The V3.1 files keep the same codes, size and speed as KTQ-V1; only the scales are retrained by QAD against bf16 (~14.8M scored
positions). The table gives mean KL per scored position, V3 → V3.1, with the paired per-document 95% CI. Neither read set was
used for training or selection. These are our own reads, not the leaderboard (V3.1 isn't on the board).

| size | public V3 → V3.1 | ratio [95% CI] | new gap text V3 → V3.1 | ratio [95% CI] |
|---|---|---|---|---|
| 2.00 | 0.0912 → 0.0700 | **0.767** [0.634, 0.859] | 0.1314 → 0.1042 | **0.793** [0.722, 0.850] |
| 2.50 | 0.0407 → 0.0368 | **0.904** [0.865, 0.930] | 0.0646 → 0.0551 | **0.853** [0.781, 0.906] |
| 3.00 | 0.0209 → 0.0198 | **0.948** [0.919, 0.965] | 0.0376 → 0.0326 | **0.867** [0.785, 0.940] |
| 3.50 | 0.0111 → 0.0104 | **0.936** [0.875, 0.980] | 0.0200 → 0.0180 | **0.901** [0.842, 0.969] |
| 4.00 | 0.00613 → 0.00591 | **0.964** [0.941, 0.988] | 0.0106 → 0.0103 | **0.963** [0.950, 0.974] |

- **Public** is the challenge's public corpus (596 documents).
- **New gap text** is 356 never-used public documents (long, multilingual, agentic / tool, code).
- The gain also holds through the decode-like small-batch path ([#297](docs/experiments/INDEX.md)).
- Details: [`releases/v3.1/README-v31-section.md`](releases/v3.1/README-v31-section.md).

### How KTQ-V1 is made

- **Menu:** our trellis quant of every linear at 49 levels (K 0.125–5.0 in ⅛ steps, 5.25–7.0 in ¼ steps, and 7.5; `tools/pipeline/config/v3.toml` `[ladder]`), on the challenge's
  calibration Hessians, with a joint SwiGLU scale refit (swj) for the gate / up pairs.
- **Allocation:** a per-tensor sensitivity fit, priced with measured compute costs, then an exact knapsack solve per target
  size.
- **Search:** a streaming local search over whole mixes on held-out pools, with per-document bootstrap and slice rotation.
  The final picks came from a fresh 2.8M-position slice; the public corpus never entered any decision.
- **Pipeline:** `tools/pipeline/` (package `rxq`). `config/v3.toml` pins the settings, each with the evidence behind it.
  Design: [`docs/design/v3.md`](docs/design/v3.md).

## EXL3-V2 results (Qwen3.8-27B)

Leaderboard (private corpus). EXL3-V1 (turboderp's ladder) is interpolated to the same size.

| size | bpw | KLD | top-1 | EXL3-V1 at the same size |
|---|---|---|---|---|
| 1.50 | 1.494 | 0.51233 | 73.4% | — |
| 2.00 | 1.988 | 0.16439 | 84.9% | 0.226 (−27%) |
| 2.50 | 2.494 | 0.06660 | 90.2% | 0.0902 (−26%) |
| 3.00 | 2.999 | 0.03063 | 93.6% | 0.0444 (−31%) |
| 3.50 | 3.498 | 0.01712 | 95.4% | 0.0247 (−31%) |
| 4.00 | 3.998 | 0.00828 | 96.7% | 0.0109 (−24%) |
| 4.50 | 4.500 | 0.00480 | 97.6% | 0.00549 (−13%) |
| 5.00 | 5.000 | 0.00256 | 98.2% | 0.00286 (−10%) |
| 6.00 | 5.981 | 0.000914 | 99.0% | 0.00108 (−15%) |
| 7.00 | 7.001 | 0.000450 | 99.3% | — |
| 8.00 | 8.001 | 0.000341 | 99.4% | — |
| 9.00 | 9.001 | 0.000283 | 99.4% | — |

- **Remaining sizes:** 1.75, 5.5, 6.5 and 7.5 are on the [model card](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v2-rad).
- **Data:** `data/v2/`. The mixes are in `releases/v2/mixes/`.
- **How the containers were built:** [`releases/v2/BUILD.md`](releases/v2/BUILD.md).

## KTQ-V2 (in research)

**Plan:** [`docs/design/v4.md`](docs/design/v4.md). It has three tiers:
1. **IQ8R.** No calibration data; for new or unpopular models.
2. **An easy-settings PTQ ladder.** A full 27B ladder in ≤ 50 card-hours, excluding statistics collection, that anyone can run
   with their own corpus.
3. **Hard, compute-heavy or arch-specific methods,** such as QAD, more search, longer trellis windows and arch-specific
   treatment. These are for the most popular models.

**Experiments:** every experiment has a numbered row in [`docs/experiments/INDEX.md`](docs/experiments/INDEX.md) (the status
lives there), with a dated log in `docs/experiments/log/` and untested ideas in `docs/experiments/BACKLOG.md`.

## Repository layout

| dir | contents |
|---|---|
| `tools/` | maintained code, each dir with a README: `quantize/` (our EXL3 quantizer `ourq.py`, embedding quant, `exl3-patches/`), `pipeline/` (the KTQ-V1 production quantizer `rxq`), `e3/` (CPU trellis proxy toolkit + quantizer kernels), `mix/` (`hproxy`, `radmix` container mixer, paired bootstrap), `store/`, `knapsack/`, `levels/`, `search/` (sensitivity model, streaming search, leaderboard tools `lb/`), `eval/` (KLD scoring, golden builders, RULER harness), `proxy2b/` (0.8B / 2B proxy harness), `qad/` (QAD trainers and queue) |
| `experiments/` | one folder per INDEX number that has code (`experiments/<NNN-slug>/`) |
| `releases/` | what was published: `v1/`, `v2/`, `v3/`, `v3.1/` (build / verify / publish scripts, model cards), `datasets/` |
| `corpora/` | corpus builders and provenance: `xcorp/`, `xgap/`, calib pools + ledger (`pools/`), DS4.1-F pools (`ds41/`), slice pickers |
| `data/` | result tables, one folder per topic (`data/README.md` maps topics to INDEX numbers) |
| `docs/` | experiment tracker (`experiments/`), design docs (`design/`), surveys, archive; map in [`docs/README.md`](docs/README.md) |
| `paper/` | the method paper (`ktq-paper.pdf`, LLM-written, refreshed every few days): pipeline, KTQ-V1 results, KTQ-V2 research |

Most scripts were written for our machines and still assume their layout; expect to adapt paths. Names: the repo was
`rad-exl3-mix` until 2026-12-06. Older docs and logs use the old names: EXL3-V3 = KTQ-V1, EXL3-V4 = KTQ-V2.

## Credits

Code we derive from is listed in [NOTICE](NOTICE). Ideas and work this project builds on:

- **keptn** — turned our KTQ plugins into the out-of-tree [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq) repo,
  wrote most of its arch plugins beyond qwen35 (e.g. gemma4, bailing, nemotronh, hy4flash, MoE), and quantizes other models.
  (The `ktqi` kernels and the qwen35 arch plugin are mostly ours.)
- **turboderp** — EXL3 and exllamav3 (format, trellis codes, quantiser); the EXL3-V1 ladder.
- **Tseng et al., QTIP** — the computed-codebook trellis EXL3 is based on; **YAQA** — output-side Hessians (our
  diagonal H_out variant).
- **Deadcode** — radiance, the quantization challenge and its leaderboard, and the IQR whitepapers (two-pass prefill, act order
  and bf16 row-scale ideas we tested).
- **Dylan Johnston (Dyluhn)** — radiance-exl3, which our first EXL3 kernels were based on (see NOTICE).
- **Code 000** — early EXL3 kernels, a lot of the research we read, and window residency (radiance #412), which our
  D-LSA runtime option builds on.
- **phillipxkang** — the security review and fixes of rad-quant-at-home.

License: Apache-2.0.
