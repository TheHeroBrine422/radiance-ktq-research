# experiments/338-fresh-pools-f2: second fresh judge pair F2-CX / F2-XC (w338, 12-10, INDEX #324)

w314's recipe (`../314-fresh-pools/`) repeated for two pools after w337's audit (F-CX A / F-XC A were each read 186x as deciders): **F2-CX A decides, F2-XC A confirms**, F-XC A / F-OOD A / LC-A report-only, F-CX A descriptive only, all B halves final verify once
(`corpora/pools/fresh-1210/pools-f2.json`). Documents <= 16,384 tokens, halves A / B by document (seed 338, strata = category x length band), bf16 goldens (TP2, bf16 KV, top-512, gen masks by `genmask181.py make`).

| pool | what | docs / tokens / scored rows | halves A / B |
|---|---|---|---|
| **F2-CX** | xgap-v1 **holdout** documents no golden / training set / judge / w314 pool used: multilingual-text 94, multilingual-chat 70, code-langs 52, tools-other 44, long-docs 36, long-chat 5 (only 5 of the 24 unused long chats pass dedup); no calib documents, no agent sessions (the holdout's are all used) | 301 / 782,786 / 749,924 | 149 / 152 |
| **F2-XC** | xcorp-v1 in the calib category mix (as F-XC; no agentic), no window in any golden / training token file or w314 pool | 304 / 711,060 / 627,770 | 150 / 154 |

| step | script | where |
|---|---|---|
| 1 | `used_ids338.py OUT.json` (xgap ids in any `*.meta.jsonl` under `/data/q27`), `goldwin338.py OUT.npz` (1/16 sample of 13-gram windows of every `tokens.i32` under `/data/q27`: 50 files, 134.5 M tokens, now **including** w314's F-CX / F-XC / F-OOD goldens and w335's LC) | box2 (niced); outputs to colo `/data/xgap/w338/in/` with w314's `verify209-uses.json` and the manifests of w314's pools (`f314-<pool>.manifest.jsonl`: oids never reused) |
| 2 | `select338.py sets` (dd252 index `/data/xgap/w252/dd-index.npz` + golden windows + accepted docs; cap 16,384; seed 338) | colo, 105 s; two runs (first 283 / 304 docs, cell quotas then raised to fill the long-chat shortfall: 301 / 304; xc byte-identical) |
| 3 | tar of `sets/` -> box2 `/data/q27/w338/<pool>/docs` | VM relay |
| 4 | `run338.py cx xc` (= run314 with w338 paths; card pair 0,2 by blocking flock, w232's chain232: TP2 record, merge, genmask181, check232) as queue job `W338-GOLD` at the top of w323's `queue.txt` | box2; golden `/data/q27/pools338/<pool>/golden` |
| 5 | `post338.sh` (queue job `W338-POST`): `halfidx338.py` (A lists `/data/q27/pools314b/f2{cx,xc}A.json` = document indices in golden order; **no B list is written**), `verify338.py <pool> --chat 5`, `dedupcheck338.py cx xc` | box2, CPU |
| 6 | `ev338.py base2.50 --sets f2cxA,f2xcA` (queue job `W338-BASE`; read path = ev323 / ev335, only A sets exist in its POOLS) then `baseline338.py` | box2 GPU, VM |
| 7 | `ledger338.py REPO` (roles + two `noncalib` ledger lines, idempotent) | VM |

Outputs in the repo: `corpora/pools/fresh-1210/{cx,xc}/` (manifest = ids / sources / licences / token counts / sha256 / dedup numbers / half, no text; `halves.json`; `stats.json`; `chunks.json`; `gen.u8`; `golden/kld.json`; `docs.meta.jsonl`; `verify.json`),
`dedupcheck-summary.json` + `.log`, `pools-f2.json`; `data/f2-pools-338/baseline-shipped-2.50.json`. Report: `rad-local/workers/out/w338.md`.
