# Docs

| path | what | state |
|---|---|---|
| [`ROADMAP.md`](ROADMAP.md) | plans by release (V3, V3 extras, V4 = QAD and after), research method and infrastructure, data | current |
| [`design/v3.md`](design/v3.md) | the KTQ-V1 (formerly EXL3-V3) design: int8 / int4 compute, ladder and codebooks, quantizer stack, production pipeline, embedding, head, solver, search, order of work | current (2026-11-07), open decisions marked **[decide]** |
| [`design/v4.md`](design/v4.md) | KTQ-V2 (formerly EXL3-V4): goals, decisions and the experiment plan — §0 plan state (consolidated 12-10, status fixes 12-13: quality stack, FTR recipe and the 12-12 weights-only defect, MoE side, 12-13 decisions: codebook research closed, decode design point M 4–16, lossless-packed host tables, GDN a/b in the knapsack), PTQ candidates from KL-IQR V2, PR #758, the B-list, QAD-ready format fields, test protocol | draft (12-02, updated through 12-13) |
| [`design/fig/`](design/fig/) | the full pipeline map of 12-13 (`pipeline-map-1213.mmd` Mermaid source, `.svg`, `.png`; the paper's appendix page is built from the SVG by `paper/svgmap2pdf.py`) | current (12-13) |
| [`design/profiling-protocol.md`](design/profiling-protocol.md) | per-architecture, focused, repeatable profiling packets (replaces w310's full factorial, user 12-08) | current (12-08) |
| [`design/kernel-perf-notes-2026-12.md`](design/kernel-perf-notes-2026-12.md) | KTQ-V1 kernel performance: collected notes and open items (the starting list for w256) | snapshot (12-03) |
| [`design/qad-hyperparameters.md`](design/qad-hyperparameters.md) | the full QAD / FTR hyperparameter list: every experiment states each item, known results cited | current (12-06) |
| [`CORPORA.md`](CORPORA.md) | what each corpus is used for and the allowed uses (calib pools, public, xcorp, xgap, fresh judges); locations of private ones are not in the repo | current |
| [`../paper/`](../paper/) | the readable entry point: `ktq-paper.tex` / `.pdf` (refreshed every few days; last 13 Dec, 27 pp), `createpaper.sh`, `history/` (older versions), `README.md` | current (12-13) |
| [`design/v4-pipeline.md`](design/v4-pipeline.md) | the whole KTQ pipeline as a flowchart (inputs → statistics → encode → allocation → search → healing → assembly → runtime → evaluation), per step: cost, tier, measured evidence (INDEX #s), open levers; where the chances look best (12-07) |
| [`design/ktq-v2-moe-kernels.md`](design/ktq-v2-moe-kernels.md) | KTQ-V2 MoE kernels for per-expert K (B17): K buckets per layer vs free K, launch / read-bytes costs, recommended first version (one launch, per-class rate on #217's class records), microbenchmarks, questions for keptn | draft sketch (2026-12-10, w333) |
| [`design/quantizer-native.md`](design/quantizer-native.md) | native fused KTQ-V1 quantizer in radiance libquant: what exists, what our format needs, open questions, staged plan | planning draft (2026-11-20) |
| [`design/dsv4.1f.md`](design/dsv4.1f.md) | DeepSeek-V4.1-Flash-1017 in KTQ-V1: scope, parameter / decode-read inventory, the four quantization targets, offload model, routed-expert codebook frontier, encoder plan | draft (2026-11-20) |
| [`design/eval-data.md`](design/eval-data.md) | V3's evaluation and statistics data: roles of calib / xcorp / own traces / RULER, goldens, self-generated text, xcorp as a statistics source | current (2026-11-07) |
| [`design/archive/`](design/archive/) | finished or superseded design docs: `v2.md` (how EXL3-V2 was made, V2 released), `qad-v31.md` + `qad-ideas.md` (V3.1 QAD, done), `kernel-opts.md` (V3 kernel work, 11-07 snapshot) | archived 2026-12-03 |
| [`side/`](side/) | side work in the project that is not part of the EXL3 design set: `lsa.md` (D-LSA, latent sparse attention in radiance: brief; both packages built on branches, not integrated, 2026-11-06), `lsa-residency.md` (D-LSA on radiance's window residency, #412: host / emulator tests only, 2026-11-07) | side work |
| [`experiments/`](experiments/) | every experiment and measured piece of work: `INDEX.md` (numbered, status, `folder` column → `experiments/<NNN-slug>/`), `log/2026-MM.md` (append-only entries, one file per month), `BACKLOG.md`; conventions in its README | current |
| [`research/`](research/) | literature briefs: PTQ state of the art, mix allocation, RCO, NVIDIA Model Optimizer overlap (`modelopt.md`, 2026-11-03), IQR-V4 (`iqr-v4.md`, 2026-11-04), MACaQ (`macaq.md`, 2026-11-11), the ideas passes (`archive/ideas-runs/`) | snapshots (2026-10-29/30), each with a status header saying what became of its recommendations |
  - `research/cptc.md` — CPTC (Amazon, 2611.22019): 16-state trellis, 64-byte table decode; ~2× lower DKL than the QTIP/HYB codebook on 27B (their run); reimplementation plan
  - `research/deepseek41-pr266.md` — bakon's DeepSeek-V4.1 radiance PR #266: what exists in the WIP branch, IQR's 1017 ladder result, and what our calibration dataset provides (2026-11-19)
| [`archive/`](archive/) | `ideas/` (LLM-generated research-idea passes, one folder per pass; **untested**, status of anything tried is in `experiments/`), `ideas-runs/` (raw reports of the four ideas passes, 11-02 → 11-08), `kv-corpus/` (KV-quant literature notes), `radiance-plugin-notes/` (copied 11-17 from the pre-prune release snapshot), `model-costs-aa-*.md`, `ARCHIVE-todo-backlog-2026-12.md` | archive |

Related code (2026-11-07): `tools/pipeline/` (the production quantizer pipeline, package `rxq`, merged in from its side repo; its
`config/v3.toml` pins the V3 freeze settings with their evidence from `experiments/`) and `rad-quant-at-home` (the
job system for donated compute that runs the ladder's per-tensor jobs). This repository stays the research record.

Paths: the repository was reorganized on 2026-12-03 (`tools/`, `experiments/`, `releases/`, `corpora/`); old paths in LOG / INDEX / briefs resolve through [`MOVES-2026-12.tsv`](MOVES-2026-12.tsv) (old → new, one row per file) and [`experiments/PATHS.md`](experiments/PATHS.md) (directory-level summary; `local/X` = `/workspace/rad-local/X`).
- `notes/qad-handoff.md` — QAD on KTQ-V1 quants: V3.1 recipe, code, pitfalls, MoE plan (handoff for keptn, 12-05); `notes/gradient-sensitivity-handoff.md` — gradient sensitivity handoff
