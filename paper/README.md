# Paper draft: KTQ (Knapsack Trellis Quant) for Qwen3.8-27B (DRAFT — LLM-assisted, updated 2026-12-18)

**Status: still a draft, written with LLM agents, not peer reviewed.** Refreshed 2026-12-18 (w405), 2026-12-13 (w372), 2026-12-10 (w329) and 2026-12-07 (w311, the first refresh after the KTQ
rename; from the 2026-12-04 version, w276). `docs/` (INDEX.md, the monthly logs in `docs/experiments/log/`, the design docs) stays the
source of truth; every quantitative claim in the `.tex` carries a LaTeX comment `% #NNN` with its INDEX number (or a LOG / data-file
pointer). The paper is the readable entry point for new people: refresh it every few days (AGENTS.md "Docs and logging").

- `ktq-paper.tex` — the draft; `ktq-paper.pdf` — its last build (33 pages; the PDF is not tracked in git since 697fb78f: rebuild with `createpaper.sh`). Renamed from `exl3-v2v3.*` on 2026-12-07.
- `figs.py` — figures from the repo's data files (`fig/pdf`, `fig/png`) and the KTQ-V1 leaderboard table fragment
  (`fig/tab_ktq1.tex`, from `tools/search/lb/results-2026-12-06.json`); `fig/pipeline.tex` is the hand-written TikZ pipeline figure.
- `createpaper.sh` — builds figures + PDF (two `pdflatex` passes; needs `pdflatex` with the `tikz` package, `python3` with
  `numpy` and `matplotlib`; the appendix map page also needs `rsvg-convert` and `python3` with `PIL`, see `svgmap2pdf.py`). Run `./createpaper.sh` from anywhere; the log is `build.log`.
- `AUDIT-2026-12-04.md` — claim-by-claim audit of the 11-07 draft (refers to the old file name), the basis of the 12-04 rewrite.
- `history/` — earlier drafts (11-05 … 11-07, the 12-04 text and PDF as `exl3-v2v3-2026-12-04.*`, the 12-10 text, PDF and `figs.py` as `ktq-paper-2026-12-10.*`, the 12-13 text and PDF as `ktq-paper-2026-12-13.*`), a review (w15) and change notes. `fig/pipeline.tex.2026-12-10` / `.2026-12-13` = the previous TikZ pipeline figures.

## What changed on 2026-12-18 (w405; INDEX #394)
Everything since w372 (INDEX rows #350–#389 results, LOG 12-13 → 12-18, `docs/design/v4.md`). Sources are INDEX / LOG only; numbers that exist only in a LOG entry with a different `#` than the INDEX row are cited by the INDEX row. **Interim, proxy-only and unconfirmed results are labelled in the text.**
- **Abstract, pipeline figure (`fig/pipeline.tex`, status of 12-18) and steps 1–3, 5–7:** H_out factorial read (#298 P1b), `ktquant vjp` (#384), ktquant as the encoder, psp / `psp=fast`, swj and the calibration-rows tap, Qronos retry (negative), designed-read price model (passes), RCO (parked), FTR relabelling, int8 vision tower / int8 records, per-tensor int8 serving.
- **Methodology:** 8k-capped label for the current FTR grid (the 17 December memory measurement), the "each training row once per model" rule (user 12-15) and the relabelling of V1.1-start FTR / heal screens (#359, #364, #366).
- **V1.1 section:** the fresh-row scales-only continuation (S-fresh, positive but unconfirmed).
- **Kernel passes:** new paragraph on int8 records (#365), the int8 vision op (#362) and the ktquant tile-kernel speed (#371); keptn release tags up to `ktq-2.10.1-r0.6.14`.
- **KTQ-V2 section:** joint-FTR sp8 on V1.1 (#359) and the 2M-row scope; new paragraph on low-rank / fresh-row FTR and the 8k-capped rank × tensor-count grid (#364, #366, #380, partial: T4-r32 unread); psp in ktquant + corridor `psp=fast` (#372, #379, #381; the 27B KL read is inconclusive); ktquant as the encoder (#370, #371, #372); swj needs real activations and the rad-convert gap (#385, #376); allocation price model passes (#354), RCO (#375, null, parked), top-of-menu int8 (#360, #365), vision (#361, #362), head side branch (#388, launched), Qronos retry negative (#358), agent-driven encoder research (#374, #378, #382, #389; proxy only), HEPH phases 1–2 (#369; weight-error metric only); open directions and planned items rewritten.
- **Negative-results table:** split into three float tables; new rows (Qronos retry, RCO, freed tensors under low rank, trained tensors not cheaper, joint sp8 on V1.1, int7, Gaussian swj, `psp=fast` KL, plain HEPH, first agent test).
- **Appendix:** pass-rule rows (#359 not met; S-fresh / R16-L2-fresh), compute rows (fresh FTR arms, ktquant encode, RCO), data rows (vision golden, V1.1-start training rows). The appendix map page is still the 12-13 render of the Mermaid map and says so.
- Not folded in (no tracker result yet): #368 fresh training set, #380's T4-r32 read and W391-SUM, #383 H_out dose, #386 knapsack-as-ktquant-stage design, #388 KL reads, #389 agent turns, #369 phase 3, #381's later K ≥ 5 decision beyond what is stated, the INDEX row for the 12-16 mix-spread analysis (it has no `#`).

## Checked 2026-12-13 (w373; INDEX #363 part 2)
Independent accuracy / completeness pass over the 12-13 text: date and count fixes, the row-threshold description reconciled with keptn's `nt.c`, the appendix map made vector; findings and open flags are in the worker report (`rad-local/workers/out/w373.md`). The joint-FTR table was re-run from w357's per-document files and reproduces; it stays labelled preliminary until `W357-FINAL` / `W357-BENCH` have run.

## What changed on 2026-12-13 (w372; INDEX #363)
Everything since w329 (INDEX rows #310–#362, the 19 rows relabelled by the 12-13 near-miss audit, LOG 12-10 → 12-13, `docs/design/v4.md` §0, `v4-pipeline.md`).
**Numbers not in the tracker are marked in the text** (Table "Joint sp4 FTR": the author's paired reads of w357's per-document files, script `experiments/372-paper-refresh/w357_pairs.py`).
- **Abstract, pipeline figure and steps 0–8:** new status-coloured TikZ figure (`fig/pipeline.tex`; green shipped / brown running / blue planned / grey deferred / red negative) and the full Mermaid map
  (`docs/design/fig/pipeline-map-1213.svg`, converted to a vector PDF page `fig/pipeline-map-1213.pdf` by `svgmap2pdf.py`: Mermaid's HTML labels are replaced by text first, because rsvg-convert does not draw `foreignObject`) as an appendix page; each step paragraph carries the new results.
- **Methodology:** fresh pools F2-CX / F2-XC (#324), long-chat panel LC (#321), long-document slice LD (#330); the data-use audit (#323); tail-guard rule (ratio ≥ 1.5 and absolute increase > 0.5 × median doc KL); the
  training-context rule (≥ 64k-token documents, gradients across segments, LD read); "any real gain counts", the near-miss audit (#348) and the winner's curse in the V3 search (#353).
- **V1.1:** F2 / LD / vision / drafter-acceptance reads (#327, #330, #340, #318); a continuation heal of V1.1 hurts long chats (#333).
- **Kernels / runtime:** keptn's serving split (byte-sum GEMV for one row, two rows at K ≤ 2; nt_pass above, up to 128 rows; checked against keptn `main` 163ff57 in w373), decode design point M ≈ 4–16, mad L24 free at decode, V = 2 codes slower in nt_pass (#355, #357), speculation per category (#334),
  GDN state f16 (#341), vision KL (#340).
- **Negative-results table:** nine new rows (fitted-price allocators, prior replay, decode-code search, per-tensor tables, a/b above T4, soups, continuation heal, weights-only FTR dynamics, per-expert K across domains) and the
  12-13 relabels of existing rows (#86, #101, #103, #108, #129, #152 / #153, P16, #105).
- **KTQ-V2 section rewritten:** standing rules (judge against V1.1, training context, decode design point, codebook research closed); the FTR **weights-only defect** (scales frozen in #305–#338; their dynamics findings are
  unverified for joint training) with the old record condensed; the **joint-FTR restart** (checks, noise scale, 9-cell LR grid, 2M-row runs and seed twins vs the scales-only heal: ≈ equal on a typical document, a high
  weight rate hurts long chats, the benchmark rule is inconclusive across seeds); refit-off pass at 2.50; psp real at a matched seed; allocation failures and the running price model; the codes gap and the deferred longer state;
  tables / host embedding / vision / GDN state; MoE per-expert K findings; open directions (the 12-10 sliding-grid "plan" paragraph was replaced).
- **Appendix:** new data rows (F2, LC, LD), compute row, two pass rules, the full pipeline map page.
- Not folded in: the #298 factorial and the plain-psp F2 read (still unread in the tracker), #354 / #358 / #359 / #360 / #361 / #362 results (all running at the time of writing); the lead should rebuild the paper when they land.

## What changed on 2026-12-10 (w329; INDEX #315)
Everything since w311 (INDEX rows 295–309, log 12-07 → 12-09, v4.md, v4-pipeline.md, profiling-protocol.md). **Interim / unconfirmed material is labelled
as such; the w323 break-queue numbers are quoted only from the planning notes (no tracker entry yet).**
- **Fresh judge pools (#303):** F-CX / F-XC / F-OOD, halves A / B, decide / confirm / report-only, never half B (new Methodology paragraph, Appendix data rows).
  New "typical document, tail guard" paragraph (HL ratio, #267 / #272).
- **KTQ-V2 section:** objectives (UX-first, options only on the Pareto frontier); free-then-requant: K sweep of the trained tensor (K-independent gain),
  the 18-arm family screen (#305, positive but unconfirmed, tail guard fires), interim w323 pair / depth reads; refit-off check queued on the shipped mixes
  (no result); psp whole-trunk read vs the seed-1 plain control (inconclusive; seed-1 psp arm #304 pending); closed leads: post-hoc QAD-delta edits (#306),
  Qronos (#307); the probe / gradient-price / factorial runs finished and are unread; **new "FTR sliding grid" plan (described, no results)**.
- **Kernel passes:** pass 6 merged (PR #166, r0.6.3) with the interleaved A/B (#308), pass 7 (#309: one item kept, trunk GEMMs at 70–80 % of roofline),
  the #299 profiling map's lessons and the per-architecture profiling protocol replacing it.
- **Pipeline figure + steps 0–8, abstract, Setting (r0.6.3), negative table (4 new rows)** updated; stale "profiling map is running" / "factorial still being read" statements fixed.
- Not folded in (not in the tracker yet): psp seed-1 (#304), the #298 factorial read, A2 gradient prices, the w323 reads, #310+ rows (the INDEX on main ends at #309).

## What changed on 2026-12-07 (w311)
- **Names:** EXL3-V3 → **KTQ-V1** (with "formerly EXL3-V3" at first mention), V3.1 → **KTQ-V1.1**, EXL3-V4 → **KTQ-V2**; EXL3-V1 / V2 keep
  their names. New title; a "Names" paragraph in §Setting (repo `radiance-ktq-research`, runtime keptn's `radiance-ktq`); the
  bibliography entry and the `ktqi` kernel name are updated. Old tracker numbers, HF repo names and set names (JV31 …) are kept as they are.
- **Abstract** rewritten (KTQ-V1 on the leaderboard against IQR-V4 and EXL3-V2, V1.1 decode-path result, later kernel passes, the
  pipeline and KTQ-V2).
- **New §2 "The pipeline, end to end":** a TikZ flowchart (from `docs/design/v4-pipeline.md`, which is Mermaid there) and one
  paragraph per step 0–8 (cost, tier, measured results, levers), results labelled measured / unconfirmed / untested.
- **KTQ-V1 on the leaderboard:** new table (KTQ-V1 vs IQR-V4 and EXL3-V2 at equal size, interpolated), generated from the board snapshot;
  the "official score is outstanding" statement was removed (the board has the entries).
- **V1.1:** table caption states these are our own reads (not on the board); new "decode-like path" paragraph (#297 E1, passes on both pools).
- **Kernel passes:** the int8-verify "opt-in" statements are fixed (automatic per plugin since #263) and passes 3b–6 are summarised
  (#263, #277, #282–#284, #286, #294).
- **KTQ-V2 section rewritten** ("in research"): the three tiers; measured results by label — A1 (pass), free-then-requant (0.8B
  confirmed; 27B one tensor positive but unconfirmed; the 27B 70-step test inconclusive), #138 off (positive at uniform K2.5,
  unconfirmed on the mix), psp (positive but unconfirmed; arm A null), codes / speed, tier-2 allocation probes (inconclusive),
  re-scoring (#272); a planned list. The old "preliminary results" bullets that INDEX contradicted (pair code "would halve the
  dequant ALU" vs #271's ×1.03; "re-tests queued"; "a third kernel pass is running") were replaced.
- **Table of settings / negative results:** status notes for #138, C9 and the xcorp blend; five new rows (swj on scored rows, psp arm A,
  27B free-then-requant at ~70 steps, pair code / GF2, forward-only probes); the negative table is split in two so it fits a page.
- Layout: the board table is scaled to the column; no overfull boxes except 3 pt in the pipeline figure.
