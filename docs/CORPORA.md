# Corpora

What each corpus is used for. Contents and locations of the private ones are not in this repo.

| corpus | size | what | allowed uses |
|---|---|---|---|
| challenge calib (`StillDeadcode/qwen3.8-27b-quant-challenge`) | 10.26M tokens / 4,789 docs | the challenge's calibration split, in fixed pools (fit / search / qad / verify, `corpora/pools/`) | per pool (AGENTS.md data discipline) |
| challenge public | 1.69M / 596 docs | held-out split | final reporting only |
| xcorp v1 (`corpora/xcorp/`) | 96.1M tokens | built from the challenge corpus's upstream sources at pinned revisions, same categories and rendering; heads of the streams skipped, deduplicated against calib + public | training and statistics (healing, Hessians, QAD); search accept/reject with fresh draws (2026-11-04); never final picks or published numbers |
| xgap-v1 (`corpora/xgap/`, #217) | 179M tokens / 89,610 docs | labelled superset: calib (pool / judge tags) + xcorp v1 + 72.7M new (whole long docs, public agent sessions, non-Latin multilingual, long chat, 28 code languages, tool schemas); documents only, no user sessions; 10 % holdout of new docs | per the manifest tags: calib by pool rules, holdout / judges never trained on |
| private agentic traces (`corpora/xcorp/pisess.py`) | 18.5M tokens / 539 docs (v1) | our own coding-agent sessions, rendered as the challenge's agentic traces, secrets redacted | training and statistics; a share of search accept/reject on our own machines only; never published, never sent to donated compute, never final picks |
| fresh judge pools F-CX / F-XC / F-OOD (w314, 12-08; `corpora/pools/fresh-1208/`) | 300 / 304 / 300 docs, 0.71 / 0.68 / 0.93 M tokens, documents <= 16,384 tokens, halves A / B by document | never-used selection pools: F-CX = 115 calib `verify_v31` docs + 185 xgap-v1 holdout docs, F-XC = xcorp-v1 in the calib category mix, F-OOD = new public sources (mC4 non-English, Rosetta Code, Lean 4, Codeforces CoTs, Toucan / ToolACE, PDR essays + PEPs); bf16 goldens (TP2, bf16 KV, top-512) | judge only, never trained on; F-CX A / F-XC A spent as deciders since 12-10 (descriptive / report-only), B halves final verify once |
| fresh judge pools F2-CX / F2-XC (w338, 12-10; `corpora/pools/fresh-1210/`) | 301 / 304 docs, 0.78 / 0.71 M tokens, <= 16,384 tokens, halves A / B by document | second never-used pair, w314's recipe: F2-CX = xgap-v1 holdout documents (multilingual text / chat, code languages, tool chats, long docs / chats; no calib documents) none of the earlier pools used, F2-XC = unused xcorp-v1 in the calib category mix (no agentic); deduplicated against every golden / training token file, calib, public and the F-pools (13-gram windows); bf16 goldens as above | judge only, never trained on; F2-CX A decides, F2-XC A confirms, B halves = final verify once per final candidate set (`pools-f2.json`) |
| long-document judge slice LD (w342, 12-11; `corpora/pools/fresh-1210/ld/`) | 60 docs, 7.58 M tokens (6.05 M scored rows), 66,912-249,518 tokens each, halves A 29 / B 31 by document | never-used long-context judge (user rule 12-10): 16 long agent sessions / traces (Infatoshi kernelbench, thomasmustier pi sessions, championswimmer, armand0e claude-code, SWE-smith), 10 naturally long WildChat chats, 12 public git repos as repo-level long code (MIT / Apache / BSD, licence file screened), 10 books (PG-19, Gutenberg, LibreTexts texts), 12 long math / technical (arXiv, DOAB books, Lean mathlib4, the Stacks project, Rust / CPython / PostgreSQL / Kubernetes docs); 13-gram deduplicated against calib, public, xcorp-v1, xgap-v1 and every golden / training token file on box2; bf16 golden (TP2, bf16 KV, top-512); gen masks as the other judges | judge only, never trained on; LD-A gates every training change next to F2-CX A / F2-XC A, LD-B final verify once (`pools-ld.json`) |
| vision182 (`experiments/182-vision-kld-eval/`) | 450 image items (558 images) + 120 text control; 175k scored positions | public image + text chat items, 7 kinds (below), answers written by IQR-V4 S (greedy, thinking off), rendered with the Qwen3.8 chat template | evaluation only (vision KLD vs bf16, #182); non-calib, reads no challenge data; not for selection or training unless the lead decides so |

xcorp v1 by category (tokens): agentic chat 12.1M, code 12.0M, web 10.8M, reasoning 8.4M, chat 8.4M, multilingual 7.5M,
science 7.2M, books 6.6M, math 6.0M, long 4.8M, tools 3.8M, encyclopedic 3.6M, qa 3.6M, legal 1.2M.
Teacher logits for training on xcorp / the private traces are made from the bf16 model by us (no published golden).

vision182 sources (pinned HF revisions, licences as their cards / upstream state them): A-OKVQA val (Apache-2.0
annotations, COCO images) 75 photo items (45 questions, 30 detailed descriptions); TextVQA val (CC BY 4.0, Open Images)
45; DocVQA val (lmms-lab mirror, card Apache-2.0; UCSF Industry Documents pages) 75 (60 questions, 15 transcriptions);
InfographicVQA val (same mirror) 30; ChartQA test (GPL-3.0) 75 (60 questions, 15 chart-to-table); WebSight (CC BY 4.0) 30
screenshot-to-HTML + ScreenSpot (Apache-2.0) 45 UI-element questions; NLVR2 balanced dev (CC BY 4.0) 45 image pairs + MMMU
val (Apache-2.0) 30 questions with 2+ images; text control: databricks-dolly-15k (CC BY-SA 3.0) 120 prompts. Revisions
and selection: `experiments/182-vision-kld-eval/mkset.py`, `mktext.py`.
