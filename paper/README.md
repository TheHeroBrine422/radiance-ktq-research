# Paper draft: KTQ (Knapsack Trellis Quant) for Qwen3.8-27B (DRAFT — LLM-assisted, updated 2026-12-10)

**Status: still a draft, written with LLM agents, not peer reviewed.** Refreshed 2026-12-10 (w329) after 2026-12-07 (w311, the first refresh after the KTQ
rename; from the 2026-12-04 version, w276). `docs/` (INDEX.md, the monthly logs in `docs/experiments/log/`, the design docs) stays the
source of truth; every quantitative claim in the `.tex` carries a LaTeX comment `% #NNN` with its INDEX number (or a LOG / data-file
pointer). The paper is the readable entry point for new people: refresh it every few days (AGENTS.md "Docs and logging").

- `ktq-paper.tex` — the draft; `ktq-paper.pdf` — its last build (21 pages). Renamed from `exl3-v2v3.*` on 2026-12-07.
- `figs.py` — figures from the repo's data files (`fig/pdf`, `fig/png`) and the KTQ-V1 leaderboard table fragment
  (`fig/tab_ktq1.tex`, from `tools/search/lb/results-2026-12-06.json`); `fig/pipeline.tex` is the hand-written TikZ pipeline figure.
- `createpaper.sh` — builds figures + PDF (two `pdflatex` passes; needs `pdflatex` with the `tikz` package, `python3` with
  `numpy` and `matplotlib`). Run `./createpaper.sh` from anywhere; the log is `build.log`.
- `AUDIT-2026-12-04.md` — claim-by-claim audit of the 11-07 draft (refers to the old file name), the basis of the 12-04 rewrite.
- `history/` — earlier drafts (11-05 … 11-07, and the 12-04 text and PDF as `exl3-v2v3-2026-12-04.*`), a review (w15) and change notes.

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
