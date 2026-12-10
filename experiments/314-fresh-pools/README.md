# experiments/314-fresh-pools: three fresh judge pools F-CX / F-XC / F-OOD (w314, 12-08)

Three never-used, ~300-document pools (documents capped at 16,384 tokens) for the break batch's QAD / free-then-requant items, each split by document into halves A / B
(a deciding half and a confirming half; the lead chooses which is which). bf16 goldens recorded once (TP2, bf16 KV, top-512, gen mask by `genmask181.py make`).
Ledger: `corpora/pools/ledger.jsonl` (role `judge`, use `golden-f314cx|xc|ood`; F-CX's 115 calib documents one line each), roles in `ledger-roles.json`. Small outputs in `corpora/pools/fresh-1208/<pool>/`
(`manifest.jsonl` = no text: ids, sources, licences, token counts, sha256, dedup numbers, half; `halves.json`; `stats.json`; `chunks.json`; `gen.u8` + `verify.json` once recorded). Report `rad-local/workers/out/w314.md`.

| pool | what | docs / tokens |
|---|---|---|
| **F-CX** calib / xgap-like | 115 calib `verify_v31` docs (never trained on by the V3.1 finals; the 209 not in ver4 / final-c3 / the traces, fewest ledger uses first, categories proportional) + 185 xgap-v1 **holdout** docs that no golden / training set / judge ever used (cells multilingual-text 50, multilingual-chat 40, code-langs 30, tools-other 25, long-docs 20, long-chat 20; the holdout's agent sessions are all used) | 300 / 0.71 M |
| **F-XC** xcorp-like | 304 xcorp-v1 docs in the calib category mix whose 13-gram windows hit no golden / training token file on box2 and are not near-duplicates of other indexed docs (no agentic: all 300 xcorp agent sessions are also xgap training docs) | 304 / 0.68 M |
| **F-OOD** | 300 docs from new public sources (calib / xcorp / xgap / the w252 JN sets used none of them): mC4 non-English (30 languages, 60), Rosetta Code (45 tasks, 43 languages), NuminaMath-LEAN Lean 4 proofs (40), open-r1 Codeforces-CoTs reasoning chats (40), Toucan-1.5M + ToolACE tool-use chats (60), Public Domain Review essays + Python PEPs (55) | 300 / 0.93 M |

## Pipeline and rerun
| step | script | where |
|---|---|---|
| 1 | `used_ids314.py OUT.json` -> every xgap id / xcorp doc key in any `*.meta.jsonl` under box2 `/data/q27` ("used"); `goldwin314.py OUT.npz` -> 1/16 sample of the 13-gram windows of every `tokens.i32` under `/data/q27` (131 M tokens, 45 files) | box2; both outputs copied to colo `/data/xgap/w314/in/` |
| 2 | `src314.py SID... [--cap N]` (`fetch314.sh`, `refetch314.sh` after Hub 429s) -> `cand/<sid>.jsonl` (F-OOD candidates; reuses w252's `src252.py` machinery) | colo, `W252_OUT=/data/xgap/w314` |
| 3 | `select314.py sets` -> `sets/<pool>/docs/xg-fin.c<k>.jsonl` (+ meta, chunks, stats), `<pool>.manifest.jsonl`, `<pool>.halves.json`. Needs the w252 dedup index `/data/xgap/w252/dd-index.npz` (`../241-jn-read-sets/dd252.py`), the xgap manifest `/data/xgap/v1`, `in/verify209-uses.json` (verify_v31 minus final-pick sets with ledger use counts) | colo |
| 4 | tar of `sets/` -> box2 `/data/q27/w314/<pool>/docs` | VM relay |
| 5 | `sched314.py jobs314.txt --cards 0` (a copy of w309's `sched309.py`; one `@cpu` job) -> `run314.py cx xc ood`: card pair (jobs314.txt: 0,1; the first two attempts on 2,3 coincided with two box2 reboots, see the report) by blocking flock + ram lock, then w232's `chain232.py` (TP2 record, merge, `genmask181 make`, `check232`) | box2; golden `/data/q27/pools314/<pool>/golden` (+ `corpus.jsonl`, `gen.u8`, `docs/`) |
| 6 | `verify314.py <pool> --chat 5` -> `/data/q27/pools314/<pool>/verify.json` | box2 |
| 7 | `ledger314.py REPO` -> roles + ledger lines (idempotent) | VM |

Dedup (`select314.py evaluate`): sampled 13-gram windows (dd252): ext = found in the index of calib + public + xcorp-v1 + xgap-v1 (an indexed document needs another document holding the window), gold = found in any
golden / training token file, int = in a document already accepted into any pool; text rejected at >= 10 % (or >= 40 windows), chats at >= 30 % (windows ending in model-written tokens), gold >= 10 % or >= 8 windows.
Cap: text cut at a paragraph break (head), chats at the last assistant turn ending <= 16,384 tokens (10 / 4 / 0 docs cut in F-CX / F-XC / F-OOD).
