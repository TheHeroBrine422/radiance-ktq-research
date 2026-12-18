# w407: ktquant PR #12 (psp) final-head checks (dad1, RX 9070 XT, 12-18)

Head `c6af85c` (`/workspace/forks/ktquant-w407`, branch `wip/w407-psp`) = the PR rebased onto keptn main 1b3c66a + the w403 review fixes;
base build `c3b8b97` = the rebased PR before the fixes. Scripts in `code/` (dad1 `/data/w407`).

- `logs/`: builds, host / card selftests (`card-psp.log` 44 / 44 pass), out-of-range refusal, `bc.log` (base vs new records; the new psp-mode 2
  run there is the one outlier run), `det.log` (51 byte comparisons, all same), `os.log` (one-sided ffn_down, all same), `smoke.log`, `smokebase.log`, `base2.log`.
- `conv08/*.report.jsonl`: per-weight plugin report lines of the 0.8B psp=fast conversions (fast = new run 1, new2 = new run 2, base / base2 = c3b8b97).
  base run 1 is the plugin-path outlier (7 / 126 identical to the others; base2 == new 126 / 126).
