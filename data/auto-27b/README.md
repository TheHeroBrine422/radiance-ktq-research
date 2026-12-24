# AUTO's coarse stage on the 27B, K 2.5, seed 0 (INDEX #461)
Rules: `experiments/461-auto-27b/PREREG.md`. `reads/<arm>.<slice>.npz` = per scored token KL, top-1 agreement, document; `slices/` = the documents (`kld.json`).
- Verdict: `python3 an27.py reads slices` (output: `verdict.txt`)
- `auto.json` = slopes, strengths, choice on held-back fit documents; `card.jsonl` = card seconds a stage; `noise2b.json`, `same2b.json` = the code check on the 2B.
- The level (scales + norm gains; codes are the shipped seed 0 ones) is not in git: box2 `w475/lv/auto`, copy in `archive/w475-auto27-level`.
