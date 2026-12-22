# The KTQ pipeline, end to end (KTQ-V1 as built, KTQ-V2 as planned)

**What this is (12-07, user request):** a map of every step from a bf16 checkpoint to a served quant. For each step it gives what the
step does, what it costs, its tier (KTQ-V2 §1 of [`v4.md`](v4.md)), what is already measured (INDEX numbers), and the open levers. Use it
to see where improvement chances are; the candidate details live in `v4.md` §5 (B-numbers).

**Updated 12-10 (w337):** folds in INDEX #295–#321 and LOG 12-07 → 12-10. The consolidated plan (quality stack, the FTR recipe, the MoE side, B-list changes) is
[`v4.md`](v4.md) §0; this page keeps the per-step map. Labels are the INDEX labels, nothing stronger.

**Status 12-22 (w466):** adopted / dropped / open since 12-10 are listed in [`v4.md`](v4.md) §0 (status block). The diagrams and per-step notes below are older. Changes to read into them:
- *Encode:* keptn's `ktquant` is the KTQ-V2 encoder path; int8 (stock records) is the top level above K7; `psp=fast` is in review (PR #12); swj needs real activation rows, which radiance's calibration tap can now write.
- *Allocation:* f2s and gradient prices are negative as allocators (#313, #342); RCO is parked (#375); the price model (#354) and a `ktquant price` stage (#393) are built but not used.
- *Healing:* V1.1-style scale QAD stays the baseline; FTR has no measured gain over it at 2M rows / 8k cap (#380), long context untested; Qronos negative (#358).
- *Evaluation:* per-tensor proxy error is a guard only (#448); frozen-codes KL (#443) and layer-local error (#445) are the new tools.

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

## Full map (12-13) — every step as shipped in KTQ-V1 / V1.1, plus what is running, planned, deferred or rejected

Colours: **green** = shipped in KTQ-V1 / V1.1 · **yellow** = running · **blue** = planned / decided for KTQ-V2 · **grey** = deferred ·
**red, dashed** = tried and rejected / closed (INDEX #). Arrows = data flow; dotted = feeds a decision or a read.

```mermaid
flowchart TD
    classDef ship fill:#cfeccf,stroke:#2e7d32,color:#000
    classDef run fill:#fff3bf,stroke:#b8860b,color:#000
    classDef plan fill:#d6e6ff,stroke:#1f5fbf,color:#000
    classDef defer fill:#e6e6e6,stroke:#777,color:#333
    classDef nope fill:#fde2e2,stroke:#c62828,color:#555,stroke-dasharray: 5 4

    subgraph S0["0 · Inputs"]
        CK["bf16 checkpoint<br/>(Qwen3.8-27B: 64 layers, GDN + global attn, SwiGLU)"]:::ship
        CAL["calibration pools<br/>calib fit / search / qad / verify (pools-v3)<br/>+ xcorp · F2-CX / F2-XC · LC (long chats) · LD (64k–205k docs)"]:::ship
    end

    subgraph S1["1 · Statistics"]
        HIN["H_in: input Gram per linear<br/>radiance collector, calib fit pool"]:::ship
        HOUT["H_out: diagonal Σdy² (backward pass)<br/>used by two-sided LDLQ at every level (#298: −5.75 % at K2.5)"]:::ship
        GOLD["bf16 goldens (bf16 KV)<br/>+ gen mask: scored positions only"]:::ship
        GRAD["backprop gradient prices (A2)<br/>1st / 2nd order per unit"]:::run
        XBN["xcorp-blended / gen-masked H_in<br/>(#101 / #86 near-misses)"]:::plan
    end

    subgraph S2["2 · Encode one tensor at one K  (exllamav3-frac fork, patches 0001–0008, GPU)"]
        ROT["128-pt Hadamard rotation<br/>with sign vectors su / sv (suh, svh)"]:::ship
        PERM["#117 residual-stream 128-block permutation<br/>(block act order for residual readers)"]:::ship
        LDLQ["LDLQ error feedback<br/>one-sided (H_in) · then two-sided block-diagonal (H_in + H_out, #115), every level"]:::ship
        VIT["exact Viterbi trellis encode<br/>mad codebook (IQR's byte-sum hash) · L16 states<br/>256-weight tail-biting tiles · fractional K (1/8 steps)"]:::ship
        SCL["scale search per row / column"]:::ship
        RF["post-LDLQ su / sv refit<br/>OFF at 2.50-class (#138: −0.7…−1.0 %)"]:::ship
        C9["C9: per-family gain α refit (#112)"]:::ship
        SWJ["swj: joint SwiGLU gate / up scale refit on frozen codes<br/>(−6.5 % at K2.5; off above K4.5)"]:::ship
        SWJ45["swj above K4.5 (#350: 0.996 / 0.998, unconfirmed)"]:::plan
        PSP["psp encoder (two-sided in-tile coupling)<br/>−1.8 / −2.4 % same-seed, 13–30× encode"]:::defer
        CHTB["chained tail-biting (#349: −0.24 % error, needs a format change)"]:::defer
        LONGL["longer trellis state L20 / L24 (+0.014…0.036 bit, decode-free #357)<br/>needs GPU L20 / beam encoder + L field"]:::defer
        QRON["Qronos full-prefix target (#307: ×1.06)"]:::nope
        CODES["other codebooks: hash search, V = 2 / V = 4, LDS tables,<br/>per-tensor tables, GF2 (#343 #347 #355 #356 #357)"]:::nope
        ACT["act order inside the trellis (#95 null under Hadamard)"]:::nope
    end

    subgraph S2b["2b · Non-trunk tensors"]
        AB["GDN a / b: fused ssm_ab, trellis T4 (fixed rule)"]:::ship
        ABK["a / b as knapsack units K3–K6, pooled prices<br/>(#350 price curve ≈ trunk price)"]:::plan
        HEAD["LM head: trellis rows, K chosen by the knapsack"]:::ship
        EMB["token embedding: bf16, host RAM, not counted in size"]:::ship
        EMBQ["host tables: lossless packing (+ int8 per-row option, #352)"]:::plan
        VIS["vision tower bf16 · DFlash2 / MTP drafter"]:::ship
        GDNS["GDN recurrent state f16 (#341 pass, runtime option)"]:::defer
    end

    MENU["the menu: every tensor encoded at every K level it may take<br/>(cached per tensor × K)"]:::ship

    subgraph S3["3 · Allocation"]
        PRIOR["prior: weight error × depth fit (#169)"]:::ship
        KN["exact knapsack per target size<br/>(1/4-bit menu, measured bytes)"]:::ship
        SRCH["streaming local search on the search pools<br/>per-doc bootstrap, confirm slice (#183)<br/>(#353: noise ≈ 2.3 %/move; 3.x gains mostly noise)"]:::ship
        FSEL["final selection on a fresh slice"]:::ship
        PM["price model: designed band-level ±½ K reads<br/>+ gradient covariates, hierarchical fit (#354)"]:::run
        F2S["f2s / fitted prices as a standalone knapsack<br/>(#313 #342 negative)"]:::nope
    end

    subgraph S4["4 · Healing / training"]
        QAD["V1.1: scale QAD (codes fixed), 2M rows,<br/>whole docs to 128k, lr per size: −23 % (2.00) … −4 % (4.00)"]:::ship
        JFTR["joint FTR: free weights + all scales train together,<br/>batch ≈ 12–14k rows, LR grid → top 3 × 2 seeds (#345)"]:::run
        REENC["re-encode trained weights (FTR's requant)<br/>+ re-search over trained tensors"]:::plan
        SOUP["QAD soups (#350: a 2N run likely beats it)"]:::nope
        WOFTR["weights-only FTR (scales frozen: defect, #305–#338 ⚠)"]:::nope
    end

    subgraph S5["5 · Assembly"]
        ASM["quantmix → asm323 → swj323 → rxq.post<br/>.rad container per size + settings / code stamps"]:::ship
    end

    subgraph S6["6 · Runtime (radiance + keptn's radiance-ktq)"]
        AQ["activations: rotated int8, a8g128 (AQ)"]:::ship
        GEMV["M ≤ 2: byte-sum GEMV (one sudot4 a weight a row)"]:::ship
        NT["M ≥ 3 (spec decode, agents): nt_pass<br/>decode to int8 fragments + WMMA"]:::ship
        PFG["prefill: A8 GEMM (int8 WMMA)"]:::ship
        TP["TP1 / TP2 / TP4 · DFlash2 / MTP speculation"]:::ship
    end

    subgraph S7["7 · Evaluation"]
        KL["KLD vs bf16 on scored positions<br/>F2-CX A decides · F2-XC A confirms · LC-A / LD-A tail guard<br/>half B only for finals"]:::ship
        SPD["speed: c1–c8 with speculation · prefill · drafter acceptance"]:::ship
        VKL["vision KL (#340): image answers vs text control"]:::ship
    end

    CK --> HIN & HOUT & GOLD & ROT
    CAL --> HIN & HOUT & GOLD
    HIN --> LDLQ
    HOUT --> LDLQ
    ROT --> PERM --> LDLQ --> VIT --> SCL --> RF --> C9 --> SWJ --> MENU
    PSP -.-> VIT
    CHTB -.-> VIT
    LONGL -.-> VIT
    QRON -.-> LDLQ
    CODES -.-> VIT
    ACT -.-> LDLQ
    XBN -.-> HIN
    SWJ45 -.-> SWJ
    AB --> MENU
    ABK -.-> AB
    HEAD --> MENU
    MENU --> KN
    PRIOR --> KN
    GRAD -.-> PM
    PM -.-> KN
    F2S -.-> KN
    KN --> SRCH --> FSEL
    GOLD -.-> SRCH
    FSEL --> QAD
    FSEL --> JFTR --> REENC --> QAD
    SOUP -.-> QAD
    WOFTR -.-> JFTR
    QAD --> ASM
    EMB & VIS --> ASM
    EMBQ -.-> EMB
    ASM --> AQ --> GEMV & NT & PFG
    TP --- NT
    GDNS -.-> TP
    ASM --> KL & SPD & VKL
    GOLD --> KL
```

**Reading it for improvement chances (lead, 12-13):**
- **Stage 4 (healing) is where the large, proven gains are** (V1.1 −4…−23 %); joint FTR (#345 restarted 12-12 after the weights-only defect; first 2M-row reads are preliminary, see the paper) is the open lever there.
- **Stage 3 (allocation):** the search's own measurements are noise-limited (#353); better measurement (price model #354, more documents
  per move, confirm reads) beats better priors.
- **Stage 2 (encode)** is mostly settled at L16 + mad; the remaining real levers are longer L (deferred) and small recipe items
  (swj above K4.5, psp if encode time allows, chained tail-biting with a format change).
- **Stage 1:** better Hessians (xcorp-blended, gen-masked) are untested near-misses (#101, #86) and change the codes, so they need a fresh heal —
  test them bundled.
- **Stage 6 is near roofline** for dense (ktqi trunk at 70–80 % of weight-read bandwidth); the next speed is outside ktqi dense (GDN update,
  attention, drafter).

## Flowchart (12-10 version, kept for the per-step notes below)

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
    - **B1** mixed Hessians calib + xgap: earlier blends ~0.99 (#101); now a factor in w309 P1b (#298: the 12-run factorial finished 12-08, its table `box2:/data/q27/w309/results/p1b-table.md` is not yet read into the tracker);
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
  - psp: read on F-CX A / F-XC A, psp × refit-off stacking, psp as the FTR re-encoder (#322: null on 3 tensors, underpowered), cost study (w299 levers);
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
  - **T2 candidate ([12-13] NEGATIVE as an allocator, #313 / #342):** f2s = knapsack over the quantizer's own `proxy_err_2s` (no probe pass); log f2s(K) is near-linear (slope ≈ −2.0 / bit),
    two variants fixed before any read; read 12-10: 24–27 % worse than the searched pick (F-CX A 1.268 / F-XC A 1.244). Others: equalized gradient prices (B15 / B35; A2 data partial; step-0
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

1. **Healing that sticks, at T3:** FTR singles gain 0.3–4 % each (measured, #305) and far-apart tensors add (0.77–0.96); the sliding grid (paused after round 2, #312; weights-only runs, unverified for joint training) was to test whether a whole trunk
   of them keeps adding, with the long-chat tail as the risk (#317). V1.1 scale QAD stays the baseline (−23 % at 2.00 … −4 % at 4.00); FTR-on-V1.1 stacking is the first check.
2. **A cheap allocator, at T2:** A1 says shape is worth 13–25 %. f2s (#313) and a fitted gradient-price model (#342) both lost to the searched pick as standalone allocators (24–27 % and 6–75 % worse); f2s is at most an ordering key for the search (#346, positive but unconfirmed); whoever captures the shape without a search still wins T2.
3. **Free recipe fixes (now measured):** refit off at 2.50 (−1.0 / −0.7 %), psp (−1.8 / −2.4 % same-seed, 13–30× encode); mixed Hessians and gen-masked H_in remain untested on the 27B.
4. **Encode cost:** psp and FTR re-encodes add to it; it still decides whether T2 fits 50 card-h (native quantizer).
5. **Runtime:** ktqi dense is near roofline; next is the MoE pass and the drafter; MoE per-expert buckets trade VRAM for decode speed.
6. **Open risk across all of the above:** stacking is untested; and the 12-07 → 12-10 decisions were read on the same two fresh half-A slices (see the data-use audit, LOG 12-10) — rotate before the final KTQ-V2 decisions.
