# 373 — accuracy + completeness check of the 12-13 paper and the repo docs (INDEX #363 part 2)

Worker report: `rad-local/workers/out/w373.md` (not in the repo). What is here:
- `w357_pairs_rerun-1213.txt` — w372's `../372-paper-refresh/w357_pairs.py` re-run read-only on box2 (12-13, ~3:50 PM CT): every cell of the paper's
  "Joint sp4 FTR" table reproduces (HL ratio, 90 % CI, tail-guard counts, shipped baselines 0.05517 / 0.03513 / 0.11853). The official `ana357.py
  final / bench` (`W357-FINAL`, `W357-BENCH`) had not run yet.
- `w309-p1b/` — box2 `/data/q27/w309/results/p1b-table.md` + `p1b.json`: the #298 Plackett–Burman factorial (12 requants, uniform K2.5, 3 pools),
  finished 12-08 and still **not logged** in INDEX / LOG (the paper says "not read in the tracker"). Copied unchanged.
