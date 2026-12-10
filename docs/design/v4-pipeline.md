# The KTQ pipeline, end to end (KTQ-V1 as built, KTQ-V2 as planned)

**What this is (12-07, user request):** a map of every step from a bf16 checkpoint to a served quant. For each step it gives what the
step does, what it costs, its tier (KTQ-V2 §1 of [`v4.md`](v4.md)), what is already measured (INDEX numbers), and the open levers. Use it
to see where improvement chances are; the candidate details live in `v4.md` §5 (B-numbers).

**Updated 12-10 (w337):** folds in INDEX #295–#321 and LOG 12-07 → 12-10. The consolidated plan (quality stack, the FTR recipe, the MoE side, B-list changes) is
[`v4.md`](v4.md) §0; this page keeps the per-step map. Labels are the INDEX labels, nothing stronger.

**Status labels:**
- **measured** = an INDEX entry with a CI.
- **unconfirmed** = positive but not yet confirmed (one slice / seed).
- **running** = a queue is reading it now (12-10).
- **planned** = decided or proposed, not run.
- **untested** = no data yet.

**Tiers:**
- **T1:** IQ8R, no statistics.
- **T2:** easy-settings PTQ ladder, ≤ 50 card-h for a 27B ladder (statistics excluded).
- **T3:** hard, compute-heavy or arch-specific methods.

## Flowchart

```mermaid
flowchart TD
    subgraph IN["0 · Inputs"]
        CK["bf16 checkpoint"]
        CORP["calibration corpus<br/>calib · xgap · xcorp<br/>(public shared corpus planned)"]
    end

    subgraph ST["1 · Statistics"]
        HIN["H_in: input Grams per linear<br/>(radiance collector, B28)"]
        HOUT["H_out: diagonal Σdy²<br/>needs a backward pass (B32) · T3"]
        GOLD["bf16 goldens<br/>(reference logits for KLD reads)"]
    end

    subgraph EN["2 · Encode the menu (per tensor × K)"]
        ROT["Hadamard rotation (128-pt)<br/>+ #117 block order"]
        LDLQ["LDLQ + Viterbi trellis encode<br/>mad codebook · L16 window · ⅛-bit K"]
        SC["scale fits: suh / svh · C9 · swj joint SwiGLU refit (gate / up)<br/>#138 refit OFF at 2.50-class (12-10)"]
        PSP["psp encoder option (in-tile coupling)<br/>same-seed −1.8 / −2.4 %"]
        HE["head + embedding quantized separately"]
    end

    subgraph AL["3 · Allocation"]
        SENS["per-tensor sensitivity<br/>V1: weight error × depth fit (#169 prior)<br/>V2: f2s = proxy_err_2s prices (running) · gradient prices (partial)"]
        KN["exact knapsack per target size<br/>priced with measured compute cost<br/>MoE: 2–4 K buckets per layer (#319 design)"]
    end

    subgraph SE["4 · Search (T3, or anchor + shift in T2)"]
        SS["streaming local search on held-out pools<br/>per-doc bootstrap · slice rotation"]
        FS["final selection<br/>fresh xcorp slice → 2.8M-position slice"]
    end

    subgraph HL["5 · Healing (T3)"]
        QAD["QAD of scales (V3.1)"]
        FTR["FTR sliding grid (#312 running)<br/>8 writers / round, joint, re-encode per round"]
        ALT["re-search per pass over trained tensors only<br/>(f2s prices from their re-encodes)"]
        HEAL["final light scale heal (~2M rows)"]
    end

    subgraph AS["6 · Assembly / format"]
        CT[".rad container per size<br/>trunk + head + embedding (vram or host-emb)<br/>+ bf16 vision tower + DFlash2 drafter"]
        STAMP["settings / code stamps<br/>QAD-ready fields (v4 §5C)"]
    end

    subgraph RT["7 · Runtime (radiance + radiance-ktq)"]
        PF["prefill: int8 activations (A8) GEMM<br/>INT8 VERIFY ≤ 5 bpw · two-pass?"]
        DC["decode: mad-dequant GEMV<br/>TP1 / 2 / 4 · FV-A3 · drafter"]
    end

    subgraph EV["8 · Evaluation"]
        KL["KLD vs bf16 on scored positions<br/>paired per-doc HL + tail guard · two pools"]
        LB["leaderboard / public / held-out reads"]
    end

    CK --> HIN & HOUT & GOLD & ROT
    CORP --> HIN & HOUT & GOLD
    HIN --> LDLQ
    HOUT --> SC
    ROT --> LDLQ --> SC --> KN
    PSP -.-> LDLQ
    HE --> KN
    HIN --> SENS
    SENS --> KN --> SS --> FS --> QAD
    FS --> FTR --> ALT --> HEAL --> CT
    ALT -.-> SENS
    QAD --> CT
    FS --> CT
    CT --> STAMP --> PF & DC
    GOLD --> KL
    SS -. reads .-> KL
    CT --> KL --> LB
```

## Per step: cost, tier, evidence, levers

### 0 · Inputs
- **Calibration corpus.**
  - **Measured:** the V3.1 QAD gains were largest on text unlike calib (JX31 −18 to −34%), which suggests PTQ was under-calibrated
    off-distribution (#234).
  - **Levers:**
    - one shared public corpus (v4 §1);
    - **B1** mixed Hessians calib + xgap: earlier blends ~0.99 (#101); now a factor in w309 P1b (#298, reads pending);
    - per-pool size rules.

### 1 · Statistics *(not counted in the T2 budget)*
- **Costs:**
  - H_in from radiance's built-in collector (B28): about one forward pass over the corpus.
  - H_out (Σdy²) needs a **backward pass**, which radiance lacks (B32, T3).
  - bf16 goldens: one bf16 forward per read set.
- **Measured:** H_out ≈ −2% at K2.5 and ~1.4% in a mixed splice (#128). P1b re-tests it as a factor (#298).
- **Levers:**
  - B30 gen-masked H_in (untested on the 27B);
  - B34 / B8 quantized-prefix or Qronos targets (B34 did not transfer, +0.7%);
  - a radiance gradient hook, which would also feed allocation (open problem, v4 §1).

### 2 · Encode the menu
- **Cost:** ~37 min per K level per card with H_out on the block-diagonal LDLQ path (#115; ~32 min one-sided, ~190 min on the old dense
  H_out path), plus ~1,600 s CPU packing. V1 built 49 levels plus swj. This is the biggest T2 cost item.
- **Measured:**
  - swj −6.5% at K2.5 (#85 / #104);
  - C9 keeps +1.0–1.4% (#298 P1a iv);
  - **#138 refit OFF: −0.8% on 3 pools at uniform K2.5 (#298 P1a iii); on the shipped 2.50 mix −1.0 % / −0.7 % (F-CX A / F-XC A, 2 seeds, guard ok), null at 4.00 (#311)**;
  - swj on scored rows only is null (#298 P1a i);
  - psp encoder: whole trunk, same-seed C-s1 vs plain S1 −1.8 % (jc228) / −2.4 % (public16k), real (#304); seed 0 vs shipped −0.8 / −0.9 %, CIs cross 1 (#297); attention + ssm only null (#297); 13–30× encode cost (#288); tail guard fires on wildchat = re-encode noise (#317);
  - L20 window +0.014–0.028 bit at every K (#280), but it needs a record field (B36);
  - mad codebook chosen over GF2 / tables (#276).
- **Levers:**
  - refit off for 2.50-class levels (confirmed on the mixed pick; 3.0 / 3.5 unread, 4.00 null) — a free gain plus a simpler T2;
  - psp: read on F-CX A / F-XC A, psp × refit-off stacking, psp as the FTR re-encoder (#322 running), cost study (w299 levers);
  - L20 (T3, needs the format field);
  - B19 salts;
  - B23 soft LDLQ;
  - B29 per-slab K;
  - B27 per-output bias;
  - B18 codebook by K;
  - encode speed (native quantizer, `quantizer-native.md`), which decides whether T2 fits 50 card-h.

### 3 · Allocation
- **Cost:** CPU minutes (the fit and the knapsack), plus the menu reads that calibrate the fit.
- **Measured:**
  - per-tensor shape is worth a lot: uniform +13–15%, family-only +14–15%, shuffled +22–25% vs the searched pick (#297 A1);
  - the shipped menu is within 0.16% of continuous allocation (#224);
  - a neighbouring size's pick shifted by family offsets matches the pick on 3 / 3 pools (#297 A1 shift2).
- **Levers:**
  - **T2 candidate (running, #313):** f2s = knapsack over the quantizer's own `proxy_err_2s` (no probe pass); log f2s(K) is near-linear (slope ≈ −2.0 / bit),
    two variants fixed before any read, reads on F-CX A / F-XC A vs shipped 2.50 pending. Others: equalized gradient prices (B15 / B35; A2 data partial; step-0
    gradients do not predict FTR gain, abs(ρ) ≤ 0.37, #311) or forward-only ±½-bit probes (#298 P3: 51 s per probe, reliability ~0.4, correlation with gradients 0.20, inconclusive);
  - B20 drafter acceptance as a constraint;
  - B17 per-expert K for MoE as 2–4 K buckets per layer, one launch per projection (#319 design; at equal read bytes the modelled gain is ~0, so it trades VRAM for decode speed);
  - re-search per FTR pass over the trained tensors only (planned, v4.md §0.2).

### 4 · Search
- **Cost:** thousands of mix evaluations on card-hours of reads. This is T3; T2 uses anchors plus shift at most.
- **Measured:** the search's gain over the prior is part of A1's −13 to −25%. Most of it is "per-tensor shape", which a better prior
  could capture.
- **Levers:**
  - anchor search plus shifted sizes (v4 §5A);
  - better priors so the search starts closer;
  - overfit discipline: rotate pools, judge on held-out data.

### 5 · Healing
- **QAD of scales (V3.1):**
  - **Measured:** −23% at 2.00 down to −4% at 4.00; it holds on the decode path (#234, #297 E1).
  - **Cost:** ~7–8 h of 4 R9700s per size.
- **Free-then-requant (FTR):**
  - **Measured:**
    - singles: all 18 family arms improve the typical document on both fresh pools (F-CX A 0.972–0.997, F-XC A 0.961–0.996), re-encode costs ≤ 0.4 % (#305); one tensor (L44 down, 10M rows) 0.9654 on j217's clean half, still falling (#295, unconfirmed); the gain is almost independent of the tensor's K (#295 follow-up);
    - saturation is regional: pairs ≤ 4 layers apart ≈ their better single, 32–40 apart 0.77–0.96 additive, 5–29 unmeasured, joint ≈ sequential (#311, preliminary, single seed);
    - the F-CX A tail guard fires for 55 of 70 FTR re-encode arms (#317): four long multi-turn wildchat chats, ×1.4–2.6, ×5–9 when stacked at L43 / 44 (#317);
    - on the 27B at ~70 steps / tensor the 0.8B's free-then-requant gain did not transfer (#287).
  - **Running:** sliding-grid pass 1 (#312), LC panel + long-chat rows in the mix (#321), psp as the re-encoder (#322).
  - **Planned (v4.md §0.2):** joint 8 writers per round, re-encode per round, re-search per pass over trained tensors only, final light scale heal, anchors 3 / 4 first.
  - **Untested:** stacking on the V1.1 container; whether training lowers untrained neighbours' sensitivity; 5.5-tier absolute KL.
- **Alternation / re-search (B21):** now the per-pass re-search step of the FTR recipe (prices = the trained tensors' own `proxy_err_2s`).
- **Levers:**
  - tail-safe objective (P1 long-chat rows, P2 proximity penalty + stacking stop rule; P3 guard recalibration is a rule change for the user);
  - FTR on top of V1.1 scales (stacking), scale-training kept per round vs final heal only;
  - QAD hyperparameters (`qad-hyperparameters.md`).

### 6 · Assembly / format
- **Cost:** CPU packing ~1,600 s a level, plus container assembly (minutes).
- **Measured:** host-emb files are ~3–5% lower KL at 0.25–1 GiB less VRAM (V3.1 card).
- **Levers:**
  - KTQ-V2 container fields: QAD-ready fields (v4 §5C), an L field for L20, an optional per-output bias, a codebook id per record;
  - embedding placement is a deployment option, not a lever.

### 7 · Runtime
- **Measured:**
  - int8 compute ~2× V2 prefill;
  - kernel passes 2–6: 27B 2.00 TP2 decode 70.4 → 79.6 tok/s (#282–#284), head split ×0.967 (#286), FV-A3 prefill +1.8–2.4% (#294).
  - passes 6–7 (12-08 / 09): TP2 head split + FV-A3 merged in keptn r0.6.3 (#166, #286 / #294); pass 7 kept AQ form `xr` (×1.011 c1 with DFlash2, KTQI_IFACE 10 → 11; #309); ktqi trunk GEMMs sit at 70–80 % of weight-read roofline.
- **Levers:** the next speed is outside ktqi dense (radiance's GDN recurrent update ~14 % at c8, attention, the drafter); next kernel pass = ktqi MoE profiling (narrow qwen4 + wide gemma4-26b). Drafter acceptance per KTQ level
  is being read (#318). Also: dequant cost in every format choice, MoE bucket kernel (#319 design), TP2 all-reduce at 1 row.
- **MoE (design, 12-10):** per-expert K as 2–4 buckets per layer in one launch per projection (`ktq-v2-moe-kernels.md`); keptn's MoE calibration + router-weighted H_down (his numbers, unconfirmed here) feed step 1.

### 8 · Evaluation
- **Rules:** KLD on scored positions only, paired per-document HL plus a tail guard on two pools, fresh pools for QAD-type decisions
  (user 12-06), public data report-only.
- **Lever:** cheaper reads (in-trainer reads run 2–3% above served; fine for screens, not for finals).
- **MoE / QSA noise floor (user 12-07, keptn's Qwen4-35B-A3B table):** radiance bf16 itself reads 0.0136 KL on eval160 (routing flips
  from QSA + MoE), so a 6.5-bpw quant at 0.0148 is only +0.0011 above it. Rank MoE quants by **excess over the bf16 floor** (or on a set
  read against radiance's own bf16, like keptn's wikitext2 column), and report the floor with every MoE read (as the DS4.1-F lessons say).

## Where the chances look best (lead's read 12-07; updated 12-10 by w337)

1. **Healing that sticks, at T3:** FTR singles gain 0.3–4 % each (measured, #305) and far-apart tensors add (0.77–0.96); the sliding grid (running) tests whether a whole trunk
   of them keeps adding, with the long-chat tail as the risk (#317). V1.1 scale QAD stays the baseline (−23 % at 2.00 … −4 % at 4.00); FTR-on-V1.1 stacking is the first check.
2. **A cheap allocator, at T2:** A1 says shape is worth 13–25 %. f2s (running, #313) is the cheapest candidate; whoever captures that without a search wins T2.
3. **Free recipe fixes (now measured):** refit off at 2.50 (−1.0 / −0.7 %), psp (−1.8 / −2.4 % same-seed, 13–30× encode); mixed Hessians and gen-masked H_in remain untested on the 27B.
4. **Encode cost:** psp and FTR re-encodes add to it; it still decides whether T2 fits 50 card-h (native quantizer).
5. **Runtime:** ktqi dense is near roofline; next is the MoE pass and the drafter; MoE per-expert buckets trade VRAM for decode speed.
6. **Open risk across all of the above:** stacking is untested; and the 12-07 → 12-10 decisions were read on the same two fresh half-A slices (see the data-use audit, LOG 12-10) — rotate before the final KTQ-V2 decisions.
