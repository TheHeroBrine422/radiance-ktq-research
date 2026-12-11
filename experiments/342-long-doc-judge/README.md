# experiments/342-long-doc-judge: long-document judge slice LD (w342, 12-10 / 12-11, INDEX #330)

User rule (AGENTS.md 12-10): every decision on a training change also reads a long-document judge slice (64k-256k-token documents, fresh, deduplicated, halves A / B), because F2-CX / F2-XC / F-* / LC are <= 16k-token pools.
**LD** = 60 fresh public documents of 66,912-204,891 Qwen3.8 tokens (7.21 M tokens, 5.75 M scored rows; **capped at 205,000 tokens: radiance's TP2 KV pool holds 209,872 tokens, a 249k document is refused (`kld: document 0 is 249518 tokens and the KV pool holds 209872`); 256k would need TP4 = all four cards**), five cells (composition in `corpora/pools/fresh-1210/ld/`, report `rad-local/workers/out/w342.md`).
Rules: **LD-A decides / gates** (read next to F2-CX A / F2-XC A for any training change), **LD-B = final verify once**, never read for a choice; LD is never trained on.

| step | script | where |
|---|---|---|
| 1 | `collect342.py SOURCE --want N` : stream one xgap-v1 registry source (same adapters / chat rendering / agent-session converters as xgap-v1, `/data/xcorp/ds41/agt/raw` snapshots for sessions), keep every document of 65,536-250,000 tokens (a longer one: head cut at a paragraph / assistant-turn boundary) | colo `/data/xgap/w342/cand/` |
| 2 | `repos342.py` : public git repos (shallow clones, MIT / Apache / BSD / ISC / PostgreSQL / PSF / CC-BY / GFDL screened from the LICENSE file) as repo-level documents: files in path order `# <path>\n<content>`, blocks <= 250k tokens (code repos and doc trees: Python / Rust / Go / TS / JS / C / Java / Ruby code, Lean mathlib4, the Stacks project, Rust book / reference, CPython / PostgreSQL / Kubernetes docs) | colo |
| 3 | `goldwin342.py` (13-gram window sample of every `tokens.i32` under `/data/q27`: 52 files, 136.0 M tokens, incl. F-CX / F-XC / F-OOD / LC / F2) and `used_ids342.py` | box2 (niced) |
| 4 | `select342.py sets` : dedup (dd252 index of calib + public + xcorp-v1 + xgap-v1, goldwin, accepted docs; thresholds scaled for length) + quotas per cell (agentic 16, long-chat 10, long-code 12, books 10, math-tech 12; round robin over sources, seed 342), repos cut at a file boundary to a log-uniform length target, halves A / B by (cell, length band), chain232 input layout | colo |
| 4b | `cap342.py sets3 sets4 205000` : the 11 selected documents above 205,000 tokens cut to their head (same ids / halves / chunks), tokens, scored rows and dedup numbers recomputed, chunk files rewritten while the chain was already recording chunk 4 (chunks 0-3 had failed with the KV error, `.tp4` markers removed, claims reset) | colo -> box2 |
| 5 | `run342.py ld` (queue job `W342-GOLD`, cards 1,3): w232's chain232 (TP2, bf16 KV, top-512, chunk 0 = the single longest document), genmask181, check232 | box2 -> `/data/q27/pools342/ld/golden` |
| 6 | `verify342.py ld --chat 5`, `halfidx342.py` (writes only `ldA.json`), `dedupcheck342.py ld` (all-window audit against the goldens' groups), `ledger342.py REPO` | box2 / VM |
| 7 | `ev342.py NAME --level TRUNK --sets ldA --card N` (the w338 / w323 read path, long documents carry the KV buffer) then `analyze342.py` (paired HL ratios, tail guard) | box2 |
