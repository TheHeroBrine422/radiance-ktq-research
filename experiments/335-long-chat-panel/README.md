# 335 — long-chat panel (LC) + step-0 read + coverage fix P1 for FTR's tail (w335, INDEX #321)

Report: `rad-local/workers/out/w335.md` (lead's copy). Background / pre-registered tests: `rad-local/workers/out/w331.md` §4 (code `experiments/331-ftr-tail/`).

## Pipeline and rerun
| step | script | where |
|---|---|---|
| refresh "used" ids + golden windows | `/data/q27/w314/tools/used_ids314.py`, `goldwin335.py` (w314's window set + the token files that appeared since: w314's three goldens, w316's swj meta) | box2 |
| panel selection | `select335.py` (reuses w314's dd252 / genmask181): tier 1 xgap-v1 **holdout** WildChat / oasst2 chats in no used-id list and not in w314's pools; tier 2 xcorp-v1 WildChat chats; ≥ 5 assistant turns, cut ≤ 16,384 tokens at an assistant turn; the 13-gram checks of select314 (dd252 index + golden windows + accepted docs); halves by sha256 within (source, token band) | colo (`/data/xgap/w335`) |
| golden | `run335.py lc` (= run314 with W/PAIR: cards 0,2; chain232 TP2 record, bf16 KV, top-512, `genmask181 make`, `check232`) | box2 `/data/q27/pools335/lc/golden` |
| halves | `mkhalves335.py` → `/data/q27/w335/halves/lc{A,B}.json` (document indices in golden order) | box2 |
| reads | `ev335.py` (= ev323 + the sets `lcA` / `lcB`; OUT `/data/q27/w335/reads/NAME/eval-<set>.json`) | box2 |
| P1 trainer | `qad335.py` = qad323 + `--lc-docs FILE --lc-copies N` (extra copies of calib wildchat chats, spread through the base order; `plancheck335.py` = CPU check of the plan: base order unchanged, 4.80 % LC rows); `probe335.py` = probe323 with it | box2 |
| queue | `mk335.py halves|step0|p1|lcb ...` → lines for w323's `queue.txt` (`put335.sh` puts them at the top under the queue edit lock) | box2 |
| tables | `tables335.py step0|p1|lcb` (HL + 90 % document-bootstrap CI + #274 tail guard via `analyze335.py` / `robust_paired.py`) | box2 |
| ledger | `ledger335.py REPO` (golden-f335lc judge line; qad335-lc train lines for the 26 calib docs) | VM |

`corpora/pools/lc-1210/`: `manifest.jsonl` (no text: public ids, sha256, tokens, turns, dedup numbers, half), `halves.json`, `stats.json`, `lc-train-docs.json` (calib doc indices of the P1 rows).
Half B of F-CX / F-XC / F-OOD is never read; LC-B is read once at the end.
