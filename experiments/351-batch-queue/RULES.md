# w351 pre-registered rules (INDEX #339) — written 12-12 ~3:30 AM CT, before any w351 result existed

Copy on box2: `/data/q27/w351/RULES.md`. Every rule below was fixed before any w351 cell trained or was read. The five design defaults were approved by the
lead on 12-12 (reply to w351's question): grid ordering, shipped vs V1.1 B_noise, which B, the K cap, the self-written LC panel's halves; also the abort rule
and the label for the 2M read.

Data rules (common-1210): decide on F2-CX A; F2-XC A confirms; LC-A is the chat-harm read. F-OOD A is report-only. **No half B is ever read**, including LC-B,
F2-* B and the new LCS-B. bf16 KV. Scored rows only (the goldens' gen masks). Paired per-document HL ratio + 90 % document-bootstrap CI (`ana343.py` / w323
`robust_paired`). Next to every per-doc ratio: the absolute KL change. The tail guard fires only on ratio ≥ 1.5 AND an absolute increase > 0.5 × the pool's
median doc KL. Tails are judged on whole-panel means and the per-assistant-turn slope (`turn343.py`).

Training context (user rule 12-10): this is P12's testbed. The legacy mix holds documents ≤ 32k tokens; the cap is 262,144, i.e. whole documents. The window is
12,288, with gradients crossing every 1,024 boundary inside the window. State is carried detached between windows, so **the effective gradient window is 12k**.
This is a batch / lr study on P12's testbed (the same label as P12 / w349), not a long-context verdict. No long-document judge slice is read: LD-A's python read
OOMs on a pair (w348).

## Stage 0 — prune w323's gated backlog
- Every pending line in `/data/q27/w323/queue.txt` gated on `/data/q27/w345/GO_W323` is commented out with the prefix `#w351-pruned ` (never deleted;
  backup `queue.txt.bak351-prune`), **except** the lines kept below.
- Closed or superseded, so pruned:
  - grad0-bug-era probe323 arms and their chains: `T-` / `R-` / `E-` / `D-` / `CLN-` families of item 4 / 4d / 5 / 7 / 11.
    These are single / pair / N-at-once / 10M / 4.00 FTR placement probes from before the grad0 fix, superseded by the sp4 grid and the
    w343–w349 work.
  - S-chains (sequential pairs).
  - A2-K2 / A2-K3 gradient-price jobs: measured-price allocation is closed (INDEX #333, X0.2).
  - SW-* swaps.
  - `W349-T-P12attn1k` and its R / E / ROWS / ANA / S1 lines.
- Kept (still useful, not gated by w351): the FTR seed spread `T-s1-*` / `T-s2-*` arms with their chains (`R-` / `E-` / `D-` / `CLN-` of the same arm).
  The list is in the report. They stay behind the GO_W323 gate (the lead releases it).

## Stage 2 — train-side chat monitor (`chatmon`)
- **Docs:** `selmon351.py` → `/data/q27/w351/mon/chatmon.json`, 50 calib chats: 20 WildChat, 15 smoltalk2, 15 tool (hermes-fc / glaive-fc-v2 /
  when2call), seed 351.
  - pools214 pool qad / fit / search (never verify, never train214, so never trained in the grid).
  - Not in the V3.1 verify split; never judge / final / check in the ledger.
  - ≥ 2 assistant turns and ≥ 200 scored rows in the first 4,096 tokens.
- **Scoring:** calib golden (bf16 reference, official gen mask), first 4,096 tokens, 58,275 scored rows.
- **When it runs:** with every fixed eval, i.e. at step 0 and at every 0.5M-row checkpoint (see below).
  - **qad351 `--monitor-chat`** writes `mon351-chatmon.jsonl`.
  - The LC-A 4k monitor (`--monitor2 lcA4k`) runs alongside it. **It stays report-only.**
- **chatmon ratio** = the pooled KL (Σ KL / Σ rows over the 50 docs) at a monitor ÷ the run's own step-0 value.
- **Abort:** ratio ≥ 2.0 at two consecutive 0.5M monitors.
  - The trainer then writes `ABORT351.json` + `STOP` (it saves and exits).
  - The cell ends as **aborted**. Its existing checkpoints stay; no later checkpoint is read.

## Stage 3 — batch × LR grid (FTR, P12's testbed)
- **Fixed for every cell:**
  - start level shipped 2.50 (`w214/lv/2.50/trunk`), sp4 tensors down4 / o19 / out36 / down52 (host offload);
  - legacy mix (`chunks214` + calib train214), seed 1000, window Q 12,288;
  - clip-gnorm 3, clip-doc 3, no spike skip; fixed eval 20k calib rows;
  - qad351 = qad349 + the chat monitor / abort (numerics of training unchanged);
  - one card pair per cell, split 32.
- **Ordering (lead OK):** every cell uses qad349 `--streams-in-flight 8 --rotate --windows-per-step K`. The 12k column is R-rot's ordering. The batch is
  K × 12,288 positions per optimizer step; only K changes along the batch axis.
- **Rows (Amendment 1, lead 12-12 ~3:50 AM CT, before any result):** the brief's 4M rows do not exist. The legacy mix holds 2,841,372 gen rows. The lead
  chose **one clean epoch: 2.84M gen rows per cell** (`--budgets 2.84e6 --exact-ckpt-names`, no repeated documents). Steps = rows / batch: about 290 at
  K 1, 145 at K 2, 72 at K 4, 36 at K 8. Few steps at a big batch is part of what the grid measures.
  - Warmup = 5 % of the optimizer steps (`--warmup-frac 1/20`, i.e. defined in rows), then cosine-all to ~0 at 2.84M.
  - Undecayed snapshots `ckpt-raw-*` at 0.5 / 1 / 1.4 / 2 / 2.5M rows, plus the final `ckpt-2.84e+06`.
  - The fixed eval + both monitors run at step 0 and at every snapshot (`--fe-every` off otherwise).
- **Batch axis (lead OK, items 2–4):** B = w350's B_noise, the "short" estimate (docs ≤ 32,768 rows: the grid's mix holds only docs ≤ 32k).
  - Source: `/data/q27/w350/ana/bnoise-shipped-v11.json` key `shipped`.
    - If that file does not exist when the three K = 1 cells have ended (done or aborted), use `/data/q27/w350/ana/bnoise-v11.json` key `v11`.
  - Unit: u = that run's `our_batch_positions` (gen rows per 12k step).
  - **K_max** = 8 if `W349-T-Rwide8b` trained to its budget (`/data/q27/w349/runs/Rwide8b/ckpt-2e+06/.done`), else 4. The plan job waits for Rwide8b's
    queue marker.
  - Rules, in order:
    1. B not finite, or B's 90 % CI lower bound < 2u (24k) → K ∈ {1, 2, 4}.
    2. Else Kb = round(B / u) and Kq = max(2, round(B / 4u)).
       - If Kb > K_max: K ∈ {1, K_max / 2, K_max}, and the report says "the grid cannot reach B on a pair; largest tested = K_max".
       - Else if 1 < Kq < Kb: K ∈ {1, Kq, Kb}.
       - Else K ∈ {1, 2, 4}.
  - `plan351.py` writes the result to `/data/q27/w351/plan.json`.
- **LR axis:** centre(K) = 2.5e-5 × √K; cells lo / mid / hi = centre × {0.5, 1, 2}. Cell names `B{1,2,3}{L,M,H}`: B1 = K 1, B2 = the middle K, B3 = the
  largest K.
- **Reads per cell** (python path, refit-off re-encode `requant323` of the trained tensors into shipped 2.50):
  - at `ckpt-raw-1.4e+06`, labelled **"1.4M (undecayed mid-snapshot of the 2.84M cosine run)"**, and at `ckpt-2.84e+06` (the end, one epoch);
  - sets F2-CX A, F2-XC A, LC-A, plus LC-A per-row reads (`lcrows343`) for the turn slope;
  - vs shipped (`w343/reads/base2.50`; rows `w351` ROWS-base) and vs ctl8k (`w343/reads/ctl8k`).
- **Chat-safe:** LC-A vs shipped HL ≤ 1.10 with CI upper ≤ 1.30.
- **Best cell at a checkpoint (1.4M or 2.84M):** among the chat-safe cells read there, the lowest F2-CX A HL vs shipped. F2-XC A confirms; a confirm > 1.00 is
  flagged. If no cell is chat-safe, the best is the lowest LC-A HL vs shipped, flagged "no chat-safe cell".
- **Frontier table:** the best cell at 1M by the train monitors (lowest fixed-eval ratio vs step 0 among cells whose chatmon ratio ≤ 1.10, labelled monitor
  only), and at 1.4M / 2.84M by the reads. Each with its F2-CX A / F2-XC A / LC-A vs shipped, abs-floor tails and turn slope.
- **Order seed 1001 for two cells** (`S1`, `S2`), chosen once all 9 grid cells have ended:
  - Eligible = not aborted and chatmon ratio at the end (2.84M) ≤ 1.10.
  - Rank by the fixed-eval ratio at the end vs step 0 (lower is better); take the best two.
  - Fewer than two eligible → fill by the lowest chatmon ratio at the end among the non-aborted cells, then by the lowest fixed-eval ratio at the last monitor.
  - `pickseed351.py` → `/data/q27/w351/seedpick.json`. Seed cells are read like grid cells, and also vs their seed-1000 twin.

## Stage 4 — after the grid's reads (each gated on `/data/q27/w351/best.json`, written by `ana351.py` once all 9 cells' end reads, or their aborts, exist)
- **G4:** the best end-of-run cell's recipe (K, lr, shipped start, seed 1000) + w347's `--doc-weight 0.5` (floor 0.25 × the median doc KL, qad347).
  - Read like a grid cell, vs shipped and vs the best cell.
  - Positive iff F2-CX A HL vs the best cell < 1.00 with CI upper < 1.00 AND G4 is chat-safe vs shipped. Every number is reported.
- **V1.1 start (stacking):** level `w340/lv/v11-2.50/trunk` (V1.1 2.50).
  - Two cells (2.84M rows each), both with the best cell's K: `V11h` at lr = the best cell's lr ÷ 2, `V11x1` at the best cell's lr.
  - Reads vs V1.1 (`w343/reads/v11`) and vs shipped.
  - Stacking ratio = (V11 cell / V1.1) ÷ (best cell / shipped) on F2-CX A HL. Reported; no adoption rule.
- **Self-written LC panel (LCS):**
  - Regenerate the assistant turns of every LC chat (LC-A and LC-B, w335's panel) with the bf16 27B (radiance TP2, bf16 weights, thinking off). Sampling
    T 0.7 / top-p 0.8 / top-k 20 (w344 S's settings). Each turn is conditioned on the history generated so far, ≤ 3,072 tokens a turn. A turn without EOS
    drops itself and every later turn; a chat needs ≥ 3 complete turns.
  - bf16 golden (TP2 record, bf16 KV, top-512, genmask181), ledger entry. Halves follow LC's: LCS-A from LC-A chats, LCS-B from LC-B chats.
  - **Only LCS-A is read now** (the grid's best two end-of-run cells + shipped). LCS-B joins the final-verify set (read once, at the end).

## Not decided here
Adoption of any recipe (lead / user). The 2×2 data-parallel cell if B > K_max (lead). Rotating LC-A (reused by w343 / w349 / w351).
