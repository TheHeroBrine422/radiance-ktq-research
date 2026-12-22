# #449 (w463) — nemochonk-nano-95B-a7b profiling pass

radiance v2.12.0 + radiance-ktq main `e5c7336` vs main + keptn PRs #449 (`c834fca`) + #450 (`8699e91`), TP2 on box2 cards 2,3.
Results: `data/w463/` (report: `rad-local/workers/out/w463.md`).

## Rerun (box2, work dir `/hero/q27/w463`; hold the card2 + card3 locks: `tools/lock463.sh`)
1. `tools/put463.sh` (from the VM), then `tools/dl463.sh`, `tools/bld-rad463.sh`, `tools/inst463.sh main|merged` (source trees `src-ktq-{main,merged}` = `git archive` of those commits).
2. Speed: `tools/drive463.sh main:on:1 merged:on:1 merged:on:2 main:on:2 main:off:1 merged:off:1 merged:off:2 main:off:2` (client `bench463.py`); overlap off: `ovl463.sh`.
3. Correctness: `kl463.sh`, then `gkl463.sh` (greedy A/A and A/B, batch-16 KL), `ab16463.sh` (direct batch-16 A/B; its trailing PMC trial hangs).
4. Traces: `chain463.sh` or `trace463.sh TAG BUILD on|off dec:N|pf:N`; analysis `trace463.py`, `comp463.py`, `arskew463.py`; `shrink463.py` cuts traces to the window.
   `pmc463.sh` records the failed counter attempt (rocprofv3 `--pmc` hangs the TP2 server).

