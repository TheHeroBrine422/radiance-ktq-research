# w357 pre-registered rules (written 12-12 before any w357 GPU job; INDEX #345)

Brief `rad-local/workers/instr3/w357.md`; lead decisions 12-12 (contact log in the report). Nothing below is changed after its data exists; an amendment gets
its own dated section.

## Testbed (every arm)
- Start: **shipped 2.50** (`w214/lv/2.50/trunk`). Freed tensors **sp4** = down4, o19, out36, down52 (fp32 host masters from the original bf16 weights).
- **Joint training** (user 12-12 hard rule): freed weights + every trunk scale vector the heal trains. Expected run.log `trainable: 718 vectors` (714 scale
  vectors + 4 masters). A run whose trainable line differs stops and is reported, not read.
- Data: w344's finals corpus, `mkplan345.py --rounds 1 --round-rows 2e6 --heal-rows 2e6 --V 8 --Q 8192 --ranks 1 --heal-deep xg1 --dedup …`, the heal block,
  rebuilt by plan246 at **plan seed 1000** (grid, HEAL, BN, WARM) and **1001** (seed twins: different order, and which of the block's documents fill the
  2M budget). Cap 262,144 (no truncation; the 128k xg trace is whole). Window = gradient window = **8,192** tokens, state detached between windows
  (label: "window 8k"). R-rot interleaving: 8 streams in flight, **K = 3** windows from 3 different streams per optimizer step (lead 12-12: about 12.6k
  rows per step; ~150 optimizer steps per 2M rows).
- Schedules: scales = V1.1 heal (peak lr_s, warmup 8 steps, constant, linear decay over the last 20 % of rows); weights = peak lr_w, warmup 1/20 of the
  steps, cosine over the rest. Adam beta2 0.99, eps 1e-8, scale trust 0.3.
- Clipping (lead 12-12): clip-doc 3 on the **weights' segment gradients only**; clip-gnorm 3 on the global norm (scales and weights); **spike skip 5**
  (common-1210), with its firing count reported.
- Monitors every 25 steps (and step 0): fixed eval = w344's 64 monitor docs (never trained); the train-side chat monitor = w351's 50 docs minus the 10
  that the plans train (**40 docs**, first 4,096 tokens; abort at x2.0 vs step 0 on 2 consecutive monitors); LC-A 4k (report only).
- Reads: python path, one card, bf16 KV, scored rows only, Q 1,024: F2-CX A (decides), F2-XC A (confirms), LC-A (report / guard). Halves B are never read.

## §0 Checks (chk357.py, one pair, before anything else)
(a) The reference = the finals-style scale heal (sp4 freed at their originals, frozen: lr 0, host offload; scales on qad220's own single WSD schedule, 2.5e-4) is run twice (CHK-REF, CHK-REF2). The joint trainer (CHK-NEW: host
offload, lr_w 0, `--scales-lr 2.5e-4`) runs 4 steps on the same rows. PASS iff every step's train KL matches REF2 within max(1e-5 relative, 2 × |REF − REF2|)
and the scales' lr per step is equal. (b) PASS iff CHK-NEW's trainable line says 718 vectors. (c) Peak card memory of joint (NEW), weights-only (WO) and
joint at depth 131,072 (DEPTH: legacy mix, V 1). PASS iff all three ran their steps. (d) Resume (lead 12-12): CHK-NEW's spec stopped at step 2 and
resumed to 4; PASS iff steps 1-2 match CHK-NEW within 1e-5 and steps 3-4 within 1e-3 relative (rounding-level: open streams' states are rebuilt from their
prefixes). Branch snapshots under the rotation: `plancheck357.py` (CPU; 0 violations on both plans, 12-12). Everything after waits for `chk/CHK_OK`.

## §1 B_noise (bnoise357.py on run BN)
Measurement: shipped start, sp4 at their originals, no update, the whole seed-1000 plan (about 150 steps; the brief's cap is 200). Groups: scales only (exact
per-document gradients), the 4 weight tensors (count sketch m 131,072), both together. Metrics: raw (SGD) and Adam (gradient / (sqrt(v̂) + eps), v̂ from WARM =
30 joint steps at lr_s 1e-4 / lr_w 5e-5).
**Rule (the user's):** GO iff the point estimates of B_noise (positions) for **scales only and combined are both ≥ 1,000,000 in both metrics**. Then the
batch stays at ~12k (K 3) and the grid runs (`GO_GRID`). Otherwise STOP: report to the lead; nothing after runs.

## §2 LR grid
Cells J<s><w>: lr_s ∈ {H 2.5e-4, M 1e-4, L 5e-5} × lr_w ∈ {L 2.5e-5, M 5e-5, H 1e-4}, 2M rows each.
**Step-50 screen (≈ 630k rows):** a cell is a clear failure if it was aborted, or chat monitor × > 1.10 vs its step 0, or fixed eval × ≥ 1.00 (no gain).
The others are ranked by the fixed-eval ratio (lower is better). **The best 3** resume to 2M (seed 1000) and get a plan-seed-1001 twin (full 2M). If no cell
survives: STOP for the lead.
**Best cell (`ana357.py final`):** reads vs shipped. Eligible = both plan seeds read and chat-safe (LC-A HL vs shipped ≤ 1.10 in both). Best = the lowest
mean over the two seeds of the F2-CX A HL vs shipped. If none is eligible: STOP for the lead (no benchmark).

## §3 Early benchmark
Best cell (seed 1000, joint FTR 2M, re-encoded) vs **HEAL** = shipped → standard scales-only heal (nothing freed, all 720 scale vectors, HC recipe: 2.5e-4,
warmup 8, last 20 % linear, no clipping, spike skip 5; same plan, order and streams). **FTR wins iff** F2-CX A HL(FTR / HEAL) ≤ 0.985 with CI upper < 1,
**and** F2-XC A HL < 1, **and** LC-A is not worse beyond the null band (its whole-panel mean log ratio's 90 % CI is not entirely above 0; per-document LC
moves sit inside the re-encode seed band, w345 X1). Card-h per arm: trainer wall × 2 cards + re-encode card-hours. HEAL runs only after GO_GRID.
