# w323 break queue — pre-registration (written 12-09 before any arm is queued or read)

Brief `rad-local/workers/instr3/w323.md` (+ Amendments 1–3). Box2 `/data/q27/w323`; job list = `mkjobs323.py` (file order = priority); every arm below is one or more jobs there.

## Read path and labels (all arms unless stated)
- Read = w316's path (`ev323.py` = ev316 with any level / size): the trainer's forward (a8-int8, compiled scales), per-document KL sums on scored gen rows, **half A only**:
  F-CX A (`cxA`, 150 docs) **decides**, F-XC A (`xcA`, 152 docs) **confirms**, F-OOD A (`oodA`) **report-only** where listed. Half B is never indexed or read.
- Paired statistic = w316's `analyze316.py` / `robust_paired.py`: per-document ratio arm / control, Hodges–Lehmann (HL) with 90 % document bootstrap CI, ratio of means (RoM),
  tail guard (docs > 1.5× / > 2× worse; fired = w316's rule).
- Labels (w316's): **pass** = HL CI upper < 1 on F-CX A and F-XC A and guard not fired (**pass-but-guard** if fired); **positive but unconfirmed** = HL < 1 on both, CI upper < 1 on one;
  **null** = both CIs contain 1 and both points within 0.5 % of 1; **negative** = CI lower > 1 on either; **inconclusive** otherwise.
- FTR recipe (w316): free the tensor(s) from the ORIGINAL weight, train only them, 2 M gen rows, lr 1e-4 absolute, warmup 8 + cosine, clip-gnorm 3, `--clip-doc 3`, V 12 × Q 1024,
  w214 plan seed 1000, base = the shipped 2.50 level; re-encode each trained tensor at its shipped K with the production quantizer (+ C9 for writers, swj for gate / up). Control
  (unless stated) = the shipped level read through the same path (`w316 reads/base-base` for cxA / xcA; `base2.50` here adds oodA).
- Every training run writes `grad0.json`: per trained tensor the Frobenius norm of the first optimizer step's summed KL gradient (before clipping) and the top-1 % row share of its
  squared norm (Amendment 2; a candidate predictor, read later against the gains; no pass rule).
- OOM rule (Amendment 3): a trainer that runs out of memory at V 12 retries once at V 6 (the lower-memory path, fresh state); a second OOM writes `runs/NAME/OOM` and the arm's chain is
  skipped (logged `SKIPPED`). Such an arm is reported as "OOM", not as a result.
- Layer types (model config): full attention at l ≡ 3 mod 4, GDN elsewhere; every tag is checked by `fam323.check` (o / q / k / v only on attention layers, qkv / out only on GDN).
  The brief's layers needed no adjustment.

## Item 1 — #138 refit off on the shipped mixes
- Arms: whole-trunk re-encodes of the shipped 2.50 and 4.00 mixes (per-tensor K from map214) with `refit = false` (w309 P1a (iii) cfg) at seed offset 0 and 1; controls = the same
  pipeline with the release settings (`refit = "hout"`) at the same seed (same-seed pairs: off-s0 vs on-s0, off-s1 vs on-s1). One swjfit pass per size over its four re-encodes, C9 + swj applied.
- Tests whether w309's −0.8 % (uniform K2.5) holds on the release mixes. Statistic: HL(off / on) per seed, both seeds reported; **pass** = HL CI upper < 1 on F-CX A and F-XC A at
  both seeds; the other labels as above (per seed). Also read on-s0 vs the shipped level (pipeline reproduction check; expected ≈ 1, not a decision).

## Item 2 — release reads (table, no pass rule)
- KTQ-V1 levels 2.00 / 3.00 / 3.50 (w214 lv) on cxA / xcA / oodA; 2.50 + 4.00 (base reads here and w317's `250-a0 / 400-a0`, V1.1 = w317's `250-a1 / 400-a1`).
- Not queued: V1.1 2.00 / 3.00 / 3.50 (no level built on box2), 5.00–8.00, IQR / EXL3-V2 (no levels on box2), DFlash2 acceptance and RULER probes (new serving / eval code: dropped, see the report).

## Item 4 — FTR placement and pairs (2.50; Amendments 1–3)
- Notation: gain(X) = HL(KL with X trained + re-encoded / KL shipped) on the doc-level ratios; log-gain g(X) = log of the per-document ratio, summarised by HL.
- **Additivity** per pair (A, B): `add = g(A+B) − (g(A) + g(B))` computed per document on log(KL ratio vs shipped), HL + 90 % CI. add < 0 (CI) = super-additive, > 0 = sub-additive, CI covers 0 = additive.
  Reported separately for the joint arm (`J-A+B`) and the sequential arm (`S-A-B`). Descriptive (no pass rule); its CI says whether non-additivity is real.
- **Conditional gain** (4b): `KL(A then B) / KL(A)` per document (HL, CI) vs B's single gain `KL(B) / KL(shipped)`; A's survival = `KL(A+B) / KL(B)` (from the order-swapped arm `S-B-A`'s
  first step = B) vs A's single gain. Descriptive with CIs.
- New singles: down10 down30 down31 down50 out10 out29 out30 out50 o27 o31 o51 (+ 4d singles below). Reused singles: w316's 18 arms (their w316 reads).
- Pairs, each joint (`J-`) and sequential A → B (`S-A-B`, B trained on A's re-encoded level):
  same family near: down30+down31, out29+out30, o27+o31; same family far: down10+down50, out10+out50, o11+o51; cross family same / adjacent layer: down44+out44, out44+o43;
  cross family far: down12+out44; 4a: down12+out12, down44+o43, down12+o11, out12+o11, qkv44+out44, qkv12+out12, down44+k43 (low-gain check), down44+gate44, down12+gate12,
  down44+up44, gate44+out44. Joint pairs with two down / gate / up tensors are expected to OOM (w316: gate+up OOMed at 32 GB) → OOM rule.
- Order swaps (B → A): down44/out44, down12/out12, qkv44/out44, qkv12/out12, down44/gate44, down12/gate12, down44/up44, gate44/out44, down12/out44, down30/down31.
- 3-step chain `down44 → out44 → o43` (`S-down44-out44-o43`; step 2 = `S-down44-out44`), read after each step: the gain curve per added tensor.
- **4c compensation reach** (targets out44, down44; reads are NOT a shipping config): the target trained + re-encoded with a window of its neighbours' trunk linears at dense bf16
  (original weights, frozen; same window at the read). Windows: `own` = L44 except the target, `m1` = L43, `p1` = L45, `pm1` = L43–45, `m4` = L40–43 (upstream), `p4` = L45–48
  (downstream), `pm4` = L40–48. Control per window = the shipped level with the same window bf16, target not trained (`W-T-w-ctl`). Statistic: windowed FTR gain = HL(arm / its control);
  compared with the no-window gain (w316's arm vs base) by the ratio of log gains. Prediction (user, Amendment 1/2): the gain shrinks as the window grows; upstream windows remove most of it
  for writers, downstream ones little. Not queued (cannot fit one 32 GB card: 20+ dense layers): all-earlier / all-later / everything-except-target. ±4 windows may OOM (→ OOM rule).
- **4d N at once** (writers): spread8 = down4 out12 o19 down28 out36 o43 down52 out60, clustered8 = down40 out41 down42 o43 out44 down45 out46 o47; sp2 = out12+o43, sp4 = down4 o19 out36
  down52 (even across depth), cl2 / cl4 = the first 2 / 4 of clustered8. Schedules: (a) joint 2 M rows (`N-x-joint`), (b) joint N × 1 M rows for N = 4, 8 (`N-x-long`; N = 2 equals (a)),
  (c) sequential upstream first for sp2 / sp4 / sp8 / cl8 (cl2 / cl4 = prefixes of cl8), read after every step; sp4 also downstream first. (d) ALT round-robin and N = 16: not queued
  (ALT is w298's schedule, not ported to qad323 in this pass; N = 16 cannot fit). Reported: total gain, gain per tensor, vs the sum of single log-gains, card-h per arm. Descriptive.

## Item 3 — FTR seed 2 (data-order seed 1, `s1-<tag>`) for w316's 18 arms
- Same recipe (down44 here gets `--clip-doc 3`; w306's arm had none). Statistic: each arm's HL vs base as in w316 + the seed-to-seed agreement of the 18 gains (Spearman, |difference|). Labels as above.

## Item 5 — 10 M rows (w306's ext plan) on out44, out12, o11, down12 (`L10M-<tag>`): HL vs base; 10 M vs 2 M paired HL(L10M / w316 arm). Labels as above.

## Item 6 — tail-safe objectives (out44, o11; 2 M rows; oodA report-only)
- `tail-cap3`: a segment (≤ 1024 tokens of one document) with per-row KL > 3 × the running median has its loss scaled to that cap (a per-segment KL cap, not per whole document);
  `tail-worst10`: segments above the running 90 % quantile of per-row KL get weight 2 (a mean-of-worst-k term); `tail-clip1.5`: `--clip-doc 1.5` (stronger per-segment gradient clip).
- Control: the same tag's w316 arm (clip-doc 3) and the shipped level. Question: does the F-CX A tail guard stop firing (docs > 1.5× / 2× worse vs shipped) while the HL gain stays within
  0.5 % of the w316 arm's? **pass** = guard not fired on F-CX A and F-XC A and HL CI upper < 1 on both.

## Item 7 — FTR at 4.00 (`k4-<tag>`: out44 out12 o11 o43 down12 down44 qkv12 qkv44; base = shipped 4.00; qkv = the best of the rest in w316's F-CX A ranking). Control = `base4.00`. Labels as above.

## Item 8 — B3 refit for clipped cells: **not queued** (needs a new quantizer option; dropped this pass, see report).

## Item 9 — A2 gradient prices at uniform K3 / K2 (w308 sets a–d = plan steps 0 / 50 / 100 / 150 × 50 steps, 8-layer groups) on w308's uniform levels. No read, no pass rule (inputs for allocation).

## Item 10 — scale-QAD on uniform trunks: **not queued** (Amendments 1 / 3 take card time from items 11 then 10).

## Item 11 — filler (last): seed 3 (data-order seed 2, `s2-<tag>`) for out44 out12 o11 down12 qkv12 o43; 10 M rows for qkv12 o43 qkv44 gate12. As items 3 / 5.
