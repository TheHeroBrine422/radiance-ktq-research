# Paper draft: EXL3-V2 / V3 / V3.1 (DRAFT — LLM-assisted, updated 2026-12-04)

**Status: still a draft, written with LLM agents, not peer reviewed.** Updated 2026-12-04 (w276) from the 2026-11-07 version, which
predated the V3 release. `docs/` (INDEX.md, the monthly logs in `docs/experiments/log/`, the design docs) stays the source of truth;
every quantitative claim in the `.tex` carries a LaTeX comment `% #NNN` with its INDEX number (or a LOG / data-file pointer).

- `exl3-v2v3.tex` — the draft; `exl3-v2v3.pdf` — its last build (13 pages).
- `AUDIT-2026-12-04.md` — claim-by-claim audit of the 11-07 draft (confirmed / changed / superseded / unsupported), the basis of
  the rewrite.
- `figs.py` — figures from the repo's data files (`fig/pdf`, `fig/png`); `createpaper.sh` builds figures + PDF.
- `history/` — earlier drafts (now incl. the 11-07 text and PDF), a review (w15) and change notes.

## What changed on 2026-12-04
- **V3 as released (11-20):** mad codebook, int8 A8 compute (`a8g128`), fractional K in eighths / quarters (49 levels), R16 head,
  trellis / host embedding, ssm_ab as trellis, TP2 / TP4, vision + DFlash2 bundle; the quantiser stack as shipped (H_out at every
  level on the block-diagonal LDLQ, swj to K4.5, H_out-weighted refit, C9, tile CD on attn_qg, residual block order); the search,
  the M1 sensitivity model, the two-phase picks, the 16-size release ladder (public KL, scored positions) and the V3 vs V2 / IQR-V4
  reads, with the in-sample caveat for the IQR comparison.
- **V3.1:** scale-only distillation (recipe, lr ladder per size, data plan, results on report-only sets, mean vs median gains and
  the blow-up documents, what did not help).
- **Kernel passes** (#164 / #175 / #179, #243, #256), with hardware (R9700 at 210 W, RX 9070 XT, gfx1201) and the baseline caveat.
- **Retired from the 11-07 text:** the accurate / fast variant plan, A4 / int4 grid / f16 path, the "mul1 stays" and "H_out not below
  K4" conclusions, the V3 projection, the old healing plan; writers are documented as not shipped.
- **New sections:** allocation / search / release; methodology notes on seed floors (#116) and how few documents decide a read
  (#258 / #259); ongoing V4 work, marked preliminary.
- Names unchanged: EXL3-V1 / V2 / V3 throughout; no per-document data, traces, hosts or private material.
- `figs.py`: one data point added to the pairs figure (the second K4 H_out pair); figures otherwise as before. The speed figure's
  caption now says its V3 band was a pre-build target.
