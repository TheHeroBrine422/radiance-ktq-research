# Backlog (DRAFT, w251, 2026-12-02): untested ideas only

Draft of `BACKLOG.md` for the user's review; the original is untouched. **Only ideas not yet tested.** Done work is in `INDEX.md` /
`LOG.md`; EXL3-V4 candidates live in `docs/design/v4.md` (B1–B18) and appear here as one-line pointers; tested-negative, superseded and
stale entries are one line each in *Closed* at the bottom; removed text with no INDEX / LOG record is in `ARCHIVE-todo-backlog-2026-12.md`.
Entry = title · source (file:line of the old BACKLOG unless said; date) · what · status. Candidates marked **[V4 cand. Nn]** are the w251
sweep's proposals (`rad-local/workers/out/w251.md` §1A); they are not in v4.md yet (the lead decides).

## Format & codebooks
- `cub` for nemochonk's dense trunk, mixed per tensor with IQ8R (int8 / bf16 activations): now running as #502.
- **Bring back `mul1` for weight-only tensors with bf16 / f16 activations, K 6.5-8 (12-22, keptn's request, user's pointer):** EXL3's own codebook is the byte sum with 8-bit bytes (`bytesum(s * 0x83DCD12D) - 510`), so it has no int8 plateau. Known on real weights: int8-grid / mul1 error 1.02 at K 6.5, 1.27 K 7, 1.69 K 7.25, 2.33 K 7.5, 3.23 K 7.75 (#94), ~4.5 K 8; 27B head K 7 mul1 vs int8 GPTQ 8.125 bpw KL x0.451 [0.378, 0.536] (#157); embedding K 8 mul1 0.55x int8 G128's error. Dropped 11-13 for one codebook + int8-only; the swap cost +1.6 % KL at 7.00 (#205). keptn's ktqi refuses it today: needs a codebook name in the format, an f16 kernel, the encoder table. First check the need on the dense part of an MoE: activations int8 vs bf16 on the same codes. Heads first: they are the most activation-sensitive (int8 head: a8 1.3e-4 vs bf16 activations 1.5e-5 KL, #157).
- (#477, 12-23) `pkb` at L20 for K 4.5 to 6 in place of V1's mad: +.051 to +.059 bit over mad L16 i.i.d.; needs two-word window reads and kernels, byte mask for int8; first read it on the 12 real tensors, and count the bytes an allocation puts there.
- **Codebook search for bf16 / f16 tensors (user 12-22):** a short autoresearch session on codebooks whose values need not fit int8, K 5-8, starting from `mul1`. Room left in simulation (L16, i.i.d.): mul1-style 6.87 / 7.79 effective bits at K 7 / 8 against 6.87 / 7.88 with ideal Gaussian values, and ~6.97 / 7.96 with 2^20 states; so the value map is nearly done at K 7, up to ~0.1 bit remains at K 8 or with more states (beam encode). Also worth searching: cheaper decode at equal quality, multipliers per K. CPU only, real-tensor check, then KL on the best. Running as #463 (12-22): runtime cost and quality first, K 5-10.
- **Block scales for the trellis at K >= 7 only (12-22, low priority):** mad above ~K 6.5 is limited by its int8 grid, not by the trellis (`data/int8-plateau-1222/`), and a scale per (row, 128 inputs) is what lets int8 do better. At K 5-6 this was already negative on attn_output / ssm_out / down_proj (#95, #110: x1.12-1.29 the error at equal bits, scales refit after the trellis). Simulated 12-22 with the scales chosen before the search: K 7 + scales (7.125 bpw) +0.10 effective bit = 0.04 bit above the straight line K 7 -> int8; K 8 + scales loses to int8 at the same size. So at most one extra menu point; next step only if an allocation wants many tensors between K 7 and int8: the 19 tensors of #360 on `run369.py`.
- **Other rotations / outlier channels** [V4 cand. N1] · ROADMAP:167, old BACKLOG:40 (SpinQuant-type learned rotations, Atom-style outlier
  channels at A8); ParoQuant's rotation instead of the 128-point Hadamard. Screen on a few tensors with the K_eff / Hessian-proxy tools
  first. Status: open. Related tested: #47, #41, #103, #106.
- **Per-tile salt plane (best-of-4 salts per tile) and i8c at every level** [V4 cand. N2] · w116 final review, user 11-12 (dropped for V3 on
  runtime cost only; TODO:1150). Est. −1…−1.5 % (P≈0.4, encoder ×3.4, side plane, prefill +1–2 %) and −0.5…−1 % (P≈0.35, prefill +2–5 %);
  one CPU test (w87 held-out two-sided proxy, K2.5 / K4, ~1 day) decides both. Status: open (partly tested: #78-03 / -04 i8c null on H_out).
- **NTRY as a per-tensor knapsack option** [V4 cand. N4] · TODO:1136 (user 11-11), #136-01, #141-03. Sub-1 only so far: NTRY 16 0.946 / 0.981 /
  0.992, NTRY 4 keeps 59 / 75 / 96 % at ~¼ cost. Status: partly tested; K ≥ 2 untested.
- **Soft / lookahead LDLQ** [V4 cand. N3] · TODO:1123 (user 11-09, "A-16"; ×N quant time for ~1 %, "at most a V4 low-bpw note"). Status: open.
- **Ternary + local healing as knapsack options** [V4 cand. N11] · old BACKLOG:731-737 (user 11-14). Per tensor / block: ternary codes (~1.6 b + scales),
  heal locally against the bf16 block output, priced like any option; fair baseline trellis K1.5-1.75 + swj at equal bytes; gate 1 = ~6 tensors,
  offline. Status: open (no INDEX row).
- **Per-output bias (and boundary diagonal affine) field** [V4 cand. N12] · old BACKLOG:194, 415, 813 (F2 "boundary diagonal affine repair",
  closed form, 0.8B ~2 h); `v3/e3/settle/w91/exl3i-fields.md`. β = (W − Ŵ)μ per linear: 0.8B K3 −1.1 % (3 / 3 seeds, #120-03), +0.005 bpw,
  an add per linear unless fused; never on the 27B. Status: open; belongs next to v4.md §C phase 1 arms.
- **Faraway F4: exact last-layer output Hessian** · old BACKLOG:415. Status: open, low.
- **Qronos revisited as an ablation (user 12-15; gated on ktquant for cheap encodes)** · vanilla Qronos lost twice here (#358: Q1 L0–7
  +1–2 % KL, QF full depth ×3) and in keptn's paper-recipe run. Our arms ran `--hin` only (no H_out), no shrinkage, full-rank correction.
  One factor at a time, layers 0–15, each read on F2-CX A / F2-XC A / LC-A against a plain re-encode on the same path (never judged on
  residual-stream error): **A0** vanilla (reference) · **A1** + H_out weighting (the objective our encoder already uses, #298 −5.75 %) ·
  **A2** + shrinkage s = 0.5 (F′ = (1−s)F + sI; distinct from the Hessian damping alpha) · **A3** + low-rank drift correction (top 16
  directions) · **A4** best two · **A5** all three. Dead if A1–A3 are all negative; ~6 encode + swj + read cycles (~1 card-h each on ktquant).
  Shrinkage value: A2 as a 3-point KL grid (s = 0.25 / 0.5 / 0.75); if it matters, a cross-validated s (estimate the correction on
  calibration half A, score its prediction of half B with the H_out-weighted objective; CPU only) **per layer × input group** (the
  correction F comes from the input moments, so tensors sharing an input — q/k/v, gate/up, GDN qkv/z — share its noise); per-tensor s only
  if the H_out-weighted CV differs materially within a group. Any data-driven s must beat the best fixed s on F2.
- **Encoder search beyond longer L (user + lead 12-15, for ktquant's modular tile searcher)** · complementary to L20 / L24 beam
  (#355 gap to bound 0.07–0.10 bit; #357 mad L24 free at decode): (a) **list Viterbi + re-ranking** of the K best paths per tile under the
  true objective (cross-tile / cross-column H_in ⊗ H_out terms that per-tile Viterbi ignores); (b) **2–3 iterative LDLQ + Viterbi passes**
  (later tiles feed back into earlier choices); (c) **joint code ↔ scale alternation** (re-encode under refit / swj scales, refit again);
  (d) stochastic / annealed path search; (e) stack / Fano decoding as a cheaper large-L search. Screen (a)–(c) on ~10 tensors by proxy error
  per encode-second next to L20 / L24 beam, then KL on the winners.
- **Low-rank error capture (I10)** · old TODO 11-01 ("fraction of tr(dW H dW^T) in the top 16 / 32 / 64 directions, ~10 tensors"). Status: open, low (measured for the lm_head only, #388: 3 / 5 / 12 % at rank 16 / 64 / 256);
  IQR2 reports the low-rank shortcut as 1.2–1.5× params for 1 %.
- **Deferred V3.5 list, never tested:** hidden-state error profile (I9), layer-cache evals (I12), SwiGLU epilogue fusion (I13), sequential
  (quantized-prefix) Hessians beyond the writers (F9; cf. v4 B8). Source: old TODO "Deferred (V3.5 or later)", ROADMAP:196-197. Status: open, low.
- **Head tile layout split for fractional K** · old BACKLOG:694-698 (w137, #175 leftover): first 128 B aligned + fractional bits in a side stream;
  head GEMV 576 → ~629 GB/s at K4.125 ≈ 0.3 % e2e decode, only if heads go fractional. Status: open, low.
- **LittleBit-2, sub-1-bit low-rank binary** · old BACKLOG:774-789 (arXiv 2603.00042v2, CC BY-NC-ND, read-only; user 11-19). Step 1: per-tensor
  spectral-tail analysis on 27B / DS41 expert data with existing Hessians. Status: open, low (V4 targets ≥ 2 bpw; DS4.1-F K ≤ 2 experts).
- **Disaggregated quantization (DQ, arXiv 2609.26333)** · ROADMAP:124. Shared-weight form is what V3 does; separate prefill weights = serving
  variant. Status: open, low.
- → v4.md B6 (GF2 codebook), B11 (wider trellis; **correction: decode is free for mad at L ≤ 24, cost is encoder time**, see w251 §1B), B18
  (codebook by K; add madpop4 / w4a4 frontier).

- **FITQ comparison (Morrowmake, 12-01; github.com/Morrowmake/fitq, spec CC BY 4.0, C99 decoder Apache-2.0; converter not released).**
  Same direction as our mad + A8 (computed LUT-free code, Hadamard + int8 activations, int8 MMA). Differences worth testing:
  (1) **V = 4 per step**: one 32-bit multiply-hash yields 4 packed uint8 weights (t2–t3: 3 instr / 4 weights), vs mad's one hash per
  weight — matters for the tile decode of the A8 prefill / 17..128-row verify GEMMs, not for batch-1 decode (mad folds into sudot4);
  (2) **L = 32** state windows (encoder must be approximate: "effort" beam); (3) **split trellis for 3.5–6 bits** = coarse trellis +
  uncoded fine bit planes (= our B19 salt plane); (4) fractional 2.5 via step width kS = 10. Tests: K_eff of t2–t6 with our CPU
  screen (CPTC method) vs mad at equal bits; tile-decode cost in the exl3i A8 / slab kernels. Their −15.8 % KL vs EXL3 claim is vs
  turboderp's fp16 EXL3 (5.26 ops / weight), unverified, and their quantizer is unreleased. No AMD kernels exist yet.

- → v4.md **B29** (moved 12-04). **Intra-tensor bit allocation (user 12-04): per-slab K instead of a uniform fractional mask.** Today K3.25 = the same 16-step mask
  (e.g. 0x8888) in every tile. Ideas: (1) choose per 128-row slab (or tile) which get the extra bit; (2) wider spreads (K2 / K5 slabs) for
  rare important slabs. Prior data = #246 w04-blockgain **D6** (0.8B, CPU): across-128-row-block ceiling ½log₂(AM/GM) of predicted block
  costs is small overall (L-weighted 0.069 bit) but large on **GDN in_proj_qkv 0.19 bit** and **attn q_proj 0.125 bit** (z 0.056, MLP ≤ 0.03);
  a sorted K3 / K2 block split vs uniform K2.5 is +9 % proxy overall (splitting costs more than it gains) but 0.84× on qkv, 0.96× on
  q_proj; restricted to those two families −3.8 % proxy vs uniform. The D6 GPU KL arms (d6u / d6s / d6r) were never run. Cheapest test:
  run them (0.8B), then the 27B ceiling via predict.py on qkv / q_proj. Format cost: per-slab K (+ per-slab suh) and kernel dispatch by
  slab K (the head already does row slabs, R16). Related, not the same: B7 permutations (zero-byte reorder) could group important
  channels into the same slabs before a split. Input-side (column-block) allocation not measured.

## Quantizer & calibration
- **HEPH encoder quality, for ktqar's HEPH task with tree-3 (#501) as the new root (user, 12-24):** more tokens for the own-row feedback (8,192 -> 16,384 was worth .12 % error), `up` again after `down`, more starts chosen on held-in error, list search scored with the true output metric, ridge / shrinkage for the larger statistics, exponents chosen again a group, free codes of dead `down` inputs. The encoder is ~3 to 5x faster now, so the time limit allows more.
- **Repair the bf16 weights in closed form, then re-encode (user, 12-23; FWSP instead of gradients).** For a matrix with the quantized model's inputs x' and the original outputs y: ridge fit W' = argmin |W'x' - y|^2 + lambda |W' - W|_H^2 from two accumulated matrices (x'x'^T, y x'^T), forward passes only, then the normal encoder on W' with the statistics of x'. Every FTR run so far used gradients and the trunk only; the head was never freed and re-encoded.
  - Known: one-shot for all matrices without a prior is much worse (#88-02: x1.53 at K 3, x2.31 at K 2). 0.8B demo (#397): 88 % of one attention output's gain survived the re-encode, 27-57 % for others; the edits overfit on 64 documents (0.924 fit, 1.045 other documents). 27B head (#463): a fit on 335k tokens gains 18 % on its documents, 0.1 % on others.
  - **Head (user, 12-23): gradient FTR instead, cheap there because the gradient stops at the head's input; draft brief w507.**
  - So: millions of tokens for the statistics (cheap, no gradients), lambda picked on other documents, one matrix after the other with new inputs. Order: 1. the head (nothing comes after it); 2. the 27B's attention and GDN outputs one by one; 3. only then stacks. Real KL, also on long documents and tool calls: long chats broke under gradient FTR.
- **GSQ (Gumbel-Softmax scalar quantization, 2604.18556)** — not for trellis codes; candidates: HEPH / MXFP4 experts baseline, a scalar-SOTA comparison point on our 27B KL judges. `docs/research/gsq.md`.
- **RLVR QAT (user 12-04, low confidence).** RL with verifiable rewards on the quantized model to recover benchmark scores. Concerns: it
  optimizes away from the bf16 model (our product is fidelity, judged by KL); NVIDIA's QAD report found task-loss QAT breaks RL-trained
  models while KL distillation preserves them; rollouts are expensive; student-written data already measured weaker than teacher text
  (#216). Only as a separate "tuned" variant, after QAD is exhausted.

  → **Tested #254 (w260):** V = 4 below mad and lc1 at K2 / K3 at any L; K1 at par only at L24 (beam, 27× encode). Open: a K1-only V = 4 code
  in the exl3i kernels if K1 tensors' decode cost matters (GPU bench needed); FITQ's −15.8 % claim stays unverified.
  → **V = 4 again at K2–5 in #347 (12-13): −0.06…−0.32 bit vs mad, dead** (codebook research closed by the user 12-13).
- **Statistics collection for a new model** [V4 cand. N10] · old BACKLOG:573-585, 381-388 (user 11-08). One combined H_in + Σdy² run, two-card
  pipelined micro-batches (~1.5–1.7×), real `causal_conv1d`, stop Σdy² at convergence; est. ~10–12 h for a dense 27B on two cards vs ~24 h.
  (Correction 12-04: V3 uses H_out at every level, #33-28 / #115; this line was stale.) Default stays H_in only (H_out gained ~−3 % at 27B). Status: open; sets the tier-2 price in v4.
- **Vision-tower calibration (image-token activations)** [V4 cand. N6] · old BACKLOG:642-645 (user 11-12). #182 measured vision KLD ×1.0 / ×1.3 / ×1.6
  (K2.5 / K4 / K6) and found nothing singling out the text-only Hessians. Status: partly tested; low. #340 (12-12) re-ported the vision read to the current stack: image KL ×1.05–1.09 / 1.19–1.24 / 1.38–1.41 of the text control at 2.50 / 3.00 / 4.00; a calibration-side fix is still untested.
- **Embedding-specific "true QAT" etc.** → see Closed (embedding is bf16 in host RAM).
- → v4.md B1 (mixed Hessians + xgap; prior #101), B2 (row-scale polish; note #138 / #196-U), B3, B8 (error feedback), B9 (asymmetric writers;
  **27B tested: #105, #165-D0**), B7 (permutation; #117 adopted, #106 dropped).

## Allocation & search
- **Eighth steps in the V2 allocation menu (user, 12-23, later):** V1's ladder has 1/8 steps up to K 5; the DW maps (#467) choose in quarter steps and compare with V1's map rounded to them. Once DW is confirmed: same measured curves, choose in eighths, judge against quarters at equal bytes. Costs only encodes of the chosen codes and one read a map. Quarter steps are the minimum (user). Evidence: snapping V1's shipped pick to quarters cost +3.2 / +0.9 / +4.3 % (#297 A1).
- **DW as the start of a search (user, 12-23):** first version = a second probe round centred on the DW map (runs in #467, K 2.5). If that still gains: V1's search loop (propose swaps, read KL, keep) started from DW instead of uniform, in eighths, with a fixed budget (10 / 30 / 100 card-h curve), so users can choose how much time to spend.
- **V2 allocation flow (user, 12-23):** probe levels with the cheapest encoder (mad L16, no psp), map from mixed KL probes (DW, #467), then one expensive final encode (L20 code, psp, long search). Several probe centres along the ladder, since KL is not linear at all sizes; the error-per-rate table comes from the final codebooks (mad / `n8` / `cub`, each in its range), not from the probe encoder. **Activations (user):** the int8 activation error doesn't fall with K and dominates near the top, so a unit's option is (K, codebook, activation type) with bytes and run time, and the probes at the higher centres also switch activation types. Being tested in #467 (weights only so far).
- **MoE allocation with two budgets, bytes and decode time (user, 12-23):** the dense trunk is sensitive and tiny in VRAM but read whole for every token. nemochonk-nano-95B, TP2, draft on (#449 profile): int8 dense trunk ~3 GB, 30 % of the c1 step (14 % at c8), its GEMM at ~86 % of bandwidth, so only fewer bits speed it up; LM head 6 %; routed experts 18 % at c1, 56 % at c8. A map by bytes alone would always send the trunk to bf16. Minimise KL under a VRAM cap and a step-time cap (c1 and c8), menu (K, code, activation type) per role. First measurement (not started): each trunk role int8 <-> bf16 on nemochonk, KL + step time, 10-12 reads. Below 8 bits needs KTQ dense records in the nemochonk plugin (today int8 / bf16 only).
- **Uncertainty-targeted probes** · old BACKLOG:757-760 (user 11-15). Bootstrap the consensus / curve model → per-tensor K band; ± probes at
  fixed size where the band is wide. Status: open, low (V4 search).
- **QAD-aware search (V3.2 question)** · old BACKLOG:493-496. Re-price sensitivities after healing; weight QAD lr by M1 sensitivity. Inputs from the
  V3.1 finals (per-tensor scale-gradient norms, per-group healing gains). Status: open.
- → v4.md B10 (1/8-bit steps; #224 says 0.16 %; real-requant menu test TODO:86; add decode price of finer K, TODO:1264), B15 (gradient
  sensitivity; baseline to beat = #169 H_out prior β 0).
- **Error dial (12-22, two independent idea runs):** price each tensor by dKL/dt along its own error (weight W + t (W_q - W), t = 1), one backward pass at a uniform encode for all tensors or experts; slopes sum to 2 x KL if KL is quadratic. Kill test: 2B at uniform K 2.5 against `price`'s fitted bands (#467); then one 27B pass. General and tool-call slopes from the same pass. LOG 12-22.
- **Late-layer replay:** store the residual stream before layers 32 / 48 once and read maps that differ only later from there (exact; late-only reads cost 1/4 to 1/2).
- **Gaussian-probe `H_out` in the encoder** instead of sampled labels (same expectation, no rare-label spikes); kill test: split-half agreement of the per-row weights.
- **Repairs per tensor by the KL slope along the repair,** tool-call slope as a constraint (needs the user's word on "no training").

## QAD
- **Head training against the trunk's error, with real data (#492 follow-up; user, 12-24):** #492 stopped at 0.3M rows with the curve still falling. (1) 1.5M rows: full head (Adam 1e-6, SGD 3e-3) and a 5,120 x 5,120 correction in front of it (26M parameters, folded into the head afterwards; the squared-error version overfitted at 335k rows, #463), plus low rank; does the gain keep growing? ~1.5 to 2 card-h (guess). (2) 15M rows only if it does; the states must be streamed (307 GB stored). K 2.0 has more to correct than 2.5.
- **Post-encode repair of the LM head (user, 12-24):** AUTO with few knobs: a scale per input channel (5,120) and gains for a handful of token groups (frequency bands, tool / control tokens, end tokens); not per token (0.8B: 88 % of the fit gain kept with scales, 63 % with token rows; per-token gain + bias null in #492; `unbias` 1.5 on the shipped 2.50 head .9952, unconfirmed). Then an LLM planner with the same tools choosing the groups, compared with AUTO. 27B first (#461's code), ~.5 card-h (guess).
- **QAD cost ladder / library QAD** [V4 cand. N9] · old BACKLOG:451-455, 292-306 (user + lead 11-07, 11-06). (1) mix-independent closed-form fits
  (library, donor-computable), (2) per-level healing, (3) per-mix end-to-end; push as much as possible into (1)–(2) so QAD amortises over sizes.
  0.8B checks: additivity of healed pieces. Status: open, low-med.
- **DFlash2-tap matching** · old BACKLOG:485-488 (user 11-13): hidden-state MSE at the five tap layers only; judged on KL and drafter acceptance.
  Status: open, low (QAD only).
- **QAD schedule leftovers** · qad-ideas B4 (calib-anneal cooldown, xcorp constant phase), B9 (1−√ cooldown), A10 (rounding-divergence diagnostic),
  A5 (tied scales, retest at 0.5M / 3e-4), A16 (Sophia-type diagonal step), B6 (prompt-side rows 0.1–0.3×), B8 (self-generated responses), E3 (per-row
  loss cap), F4 (2.25 and other sizes). Status: open, all low; V3.1 is the last QAD on the 27B.
- **Hybrid block-wise → trellis re-encode against learned targets, merged low-rank correction** · old BACKLOG:514-561 (user 11-08). Covered by v4.md §C
  phase 2 / phase 1; block-wise local-MSE stages are dead on the 27B (qad-ideas D1-D3). Status: → v4.md §C.
- → v4.md §C (QAD-ready fields; #215 value-remap null, #165 L8 worse), unfreeze-then-requant (old BACKLOG:123-131, 497-512).

- → v4.md **B31** (cost-model side, moved 12-04). **QAD gain vs saturation (user 12-03).** At low bpw the search's additive cost model (sum of per-tensor KL) over-predicts and a
  saturating fit is more accurate; QAD also helps most at low bpw (V3.1 / V3: 2.00 0.77 → 4.00 0.96). Hypothesis: saturation = the
  tensors' errors interact (not independent), and that interaction is what joint QAD training can heal but per-tensor search can't.
  Predictions: (a) the gap (additive prediction − measured KL) predicts QAD gain; (b) after QAD the model is more additive (less
  saturation); (c) for B21 (search ⇄ QAD) the cost model must be refit after each QAD round and plans priced on the post-QAD response.
  Confound: across our 5 sizes both just track bpw. Tests: (1) 27B, CPU, lead: saturation per size from kfit residuals vs the V3.1
  ratios, and re-fit kfit on V3.1 tensors (straighter?); (2) 0.8B: equal-bpw mixes with spread vs concentrated damage (different
  saturation), QAD each, correlate gain with the saturation gap (w250-style setup). Also the output-side split: QAD gain on confident
  vs uncertain teacher positions from existing V3 / V3.1 `.rows` (top-1 stats).

- **Free-then-requant follow-ups (12-04, after #253 / w265):** (a) pick which tensors to free by gradient sensitivity /
  Newton-decrement score with greedy re-scoring and a stop rule (crossarea #259 XV-B1) instead of family order; (b) the re-encode
  Hessian: student-forward (now) vs refreshed after QAD vs teacher; (c) transfer check on the 27B with the MLP-down family only before
  any recipe adoption; (d) a search refit after QAD (B21) — w265's re-encode-K arm is its smallest version; (e) MXFP4-STE → HEPH /
  EXL3 was no better than bf16 free-then-requant on single tensors (#240 P4–P6, untuned recipe); revisit only for MXFP4-native sources.

- **ktquant harness sweep mode (user 12-17, after the autoresearch prototype):** a budgeted no-LLM grid over ktquant's existing options (LDLQ damping, tile CD sweeps, drift, scale_sample, block-order variants, psp members / rounds) through the autoresearch GPU harness (fit + held-out + second seed), overnight; gives agents a tuned root.

- **FWSP-style closed-form corrections (arXiv 2611.34612, 12-18):** (a) ridge residual top-r SVD in the H-metric as a cheap initializer / replacement for the trained low-rank FTR corrections (compare with T4-r16); (b) per-output bias correction at 27B (#240: 0.974 on the 0.8B; format change → Draft only). Head version tested (#388: real, small). (c) → TODO.md *Later* (drafter per quant level). **drafter top-1 alignment to the quant it serves**: closed-form ridge on the MTP drafter's input projection / final norm / head so its top-1 matches the quantized model's top-1 (DS4.1-F DSpark first; read: acceptance length).

## MoE
- **Whole experts a card (expert parallelism) against today's width split (user 12-23).** Works today without code: `RADIANCE_NEMO_WIDTH_SPLIT=0` / `RADIANCE_EXPERTS_WHOLE=1`, uneven counts with `--expert-split`; Ernie's plugin also places experts by usage. For: full-length code rings, no slices of small experts. Against: the busiest card sets the step time (~1 ms a step at one stream in radiance's Qwen4 note). First test: nemochonk V1 file at TP2, both ways, c1-c8 and prefill, ~.3 card-h (estimate). Then usage-balanced placement. Note: w503's mixed expert sizes need the width split today.
- **MoE allocation ideas (user 12-16, parked)** for B17 / DS4.1-F: (1) **≤ P distinct expert rates per layer** (= "pools" + expert→pool assignment; matches ktqi's rate cohorts): exact in the DP via per-layer enumeration of rate sets (9-rate menu, P 4 → 255 sets) + a restricted knapsack per set; RCO as two-level logits (rate set, expert→pool); test P = 1 / 2 / 4 at equal bytes vs the routing floor. Shared experts are their own (trunk-like) units. (2) **Drop an expert** (RCO's pruning mode, 0-byte option) — only with router masking (logit −∞, top-k picks the next expert), not a near-zero K (K0.125 would still be routed and hurt); runtime change in the MoE plugins, parked (user: runtime concerns). (3) **Host-placed cold experts** as a third menu choice; with (4) **decode time as RCO's second budget** (latency table per shape × rate × format at M 4–16), see v4.md allocation follow-up.
- **Grouped-GEMM speed at small M per expert** · old BACKLOG:69 (and TODO 10-30). In prefill each expert sees only its routed tokens, so it is
  closer to bandwidth-bound than a dense linear; measure at realistic tokens per expert. Status: open (w208 has an expert bench).
- **W4A4 for cold / robust experts, 8-bit for hot ones** · TODO 10-30 (user), w208 madpop4 / mad4. Status: open → pairs with v4 B17 / B18 (R3).
- → v4.md B17 (per-expert allocation; add **NatScale**, arXiv 2610.20353: per-expert gradient sensitivity, contrast-calibrated, LP, old
  BACKLOG:456-463).

## Kernels & speed
- **Dead expert neurons of nemochonk (12-24, user's REAP idea):** no expert of 14,336 is zero (energy .86 to 1.15 of the median), but 2.2 % of all expert neurons are dead (energy < 1e-4 of the layer's median in `up` or `down`), nearly all in the first eight expert layers (18 / 6 / 9 / 10 / 3 / 3 / 7 / 2 %); 45 experts are at least half dead, the trunk has .6 %. Every layer has experts with all neurons alive, so a smaller width for a whole layer doesn't work: it needs a width per expert (record stride + kernels, both TP halves balanced). Upper limit ~2.2 % of the expert bytes = ~.85 GB at K 3.5, exact outputs otherwise. keptn has it for KTQ-V1 ("Ragged-KTQ-v1"), see `docs/design/ktq-v2-moe-kernels.md` "A width per expert"; on the 422B it saves 30+ GiB. Real REAP (dropping rarely used experts) is a different, lossy thing: 9 experts weren't picked once in 1.05M tokens a layer, about 25 fewer than 50 times.
- **Two-stage LM head for speed (12-24, user's question about a K 6 head):** a 2 to 3 bit head picks ~100 candidates, the exact rows (int8 / K 6+) rescore only those, as nemochonk's draft head already does. The head is bandwidth-bound: ~60 % of its time saved = about 6 % of nemochonk's c1 step without the draft, 3 to 4 % with it, 2 % at c8. To show first: how much probability outside the candidates sampling needs (min-p, top-p, logprobs), and KL of the resulting distribution.
Candidates for v4 §1 "one combined set of kernels" [V4 cand. N8]; status open for all unless noted.
- Wave64 decode from double-rate instructions only: running as #485 (12-23).
- **Decode at batch 4–8** · old BACKLOG:765-770 (user 11-19, BetterBench): the int8-mad path flips compute-bound (371 tok/s at conc 8, ×2.7 from conc 1;
  MXFP4→FP8 ~600). Kernel work, Opus / Fable-tier.
- **Decode kernels after radiance 1.17** · old BACKLOG:216-220: block-per-tile GEMV with K-split waves + biased-int fold; barrier-free 16-token tile;
  gated act-quant in the gate_up epilogue. Related list in `design/kernel-opts.md`.
- **Activation quantize fused into the rotation (prep) pass** · old BACKLOG:68.
- **saber-engine read for V3's kernels** · old BACKLOG:330-342 (user 11-05): FP4 prefill GEMM decode-in-tile, decode GEMV variants, fused norm + quantize.
  Not yet in `kernel-opts.md`.
- **Kernel autoresearch on other radiance kernels** · old BACKLOG:322-329 (libr4d attention, GDN scan, i8a8 tiles, D-LSA kernels); needs the
  autoresearch-v3 kernel task.
- **Small-output exl3i kernel for ssm_ab** (~0.4 ms / step) and **ssm_out producer** (+8 % gemm_us) and **GEMV epilogue / prologue fusions**:
  TODO draft "Later".
- **Autoresearch on KV quantization** · old BACKLOG:231-254 (user 11-06; parked; radiance #416 once merged). Other: **D-LSA runtime option /
  residency** (ROADMAP:131-145).

## Tools & pipeline
- **User-side mix builder / user-built sizes** · old BACKLOG:255-262, 799-803 (user 11-06 "interesting", 11-20 "meh"). Publish the store +
  sensitivity model + a small solver; download one manifest. → v4.md §1 tools (thinly provisioned tensor menu).
- **Mining with the local Qwen** · old BACKLOG:659-660; AGENTS.md "Now" 4. Status: open (user wants to restart).
- **Session archive as training contexts** · old BACKLOG:470-482 (user 11-07): pi-sessions rendered into Qwen's template, bf16 Qwen regenerates the
  assistant turns (spec-decode draft data, QAD for real-use releases); never for selection. Status: open.
- **Claude-work quality audit** · old BACKLOG:926-959 (user 11-28) → v4.md [AUD]; pass 1 running (INDEX #231).
- **Native quantizer optimisation pass; exl3r4d / exl3i kernel merge; upstream path** → TODO draft "Now" / "Blocked".

## Data, corpus & evaluation
- **RULER-style long-context probes for quants** [V4 cand. N7] · old BACKLOG:315-321. Harness built (`eval/ruler/`, w66; 0.8B / 27B probe runs),
  no V3 release check logged. Status: open (use of an existing tool).
- **Drafter acceptance as a release metric / quantized drafter** [V4 cand. N5] · old BACKLOG:263-269, 369-372, 761-763. EXL3-mad drafter vs MXFP4
  (needs the DFlash2 block to accept exl3i linears); acceptance length on held-out text. Status: open.
- **Corpus and eval design lessons** [V4 cand. N13] · old BACKLOG:590-596 (user 11-12): ship the bf16 noise floor with the goldens, score
  model-written rows only, Horvitz-Thompson expert sampling with raw dumps, pools sized per use, whole long traces for eval only.
- **Calib-like tools / agentic corpus** · old BACKLOG:343-346: our gains are largest on calib's agentic text (H_out −19 %, stack −35 % at K3) and
  least on xcorp's tools / agentic text. Status: partly addressed by xgap (#217); → v4 shared corpus.
- **Public references** [V4 cand. R1] · old BACKLOG:598-639: DS4.1-F teacher logits (brandonmusic, MIT) and the TrellisMX benchmark protocol; for the 27B
  `phaedawg/...distribution-fidelity-768x2048-v1` (KL table incl. NVFP4 and other quants), whittle-distill (top-20 logprobs, licence check),
  Distill-1M (no logprobs). All held-out / eval use or optional QAD data, ledger-recorded.
- **Intelligence vs KLD for QAT / MXFP4 sources** · old BACKLOG:900-924 (user 11-28) → v4.md §2 / §3b.
- **Serving-noise floor on the 27B** → TODO draft "Later".

## Other models
- **DeepSeek-V4.1-Flash-1017:** engram tables (quantize like an embedding, SSD-resident), thin per-expert Hessians (needs a larger corpus), HEPH on
  MXFP4 experts (→ v4.md §3b), TrellisMX comparison; old BACKLOG:446-450, 610-627, 892-899. Plan phases in TODO draft "Blocked".
- **hy4flash and Qwen Flash-Next / GLM Flash 5.3 quants:** future-model default is H_in only (user 11-08); reason to quantize hy4flash: current
  quants can likely be improved (old BACKLOG:986-989).
- **Unattributed paragraph kept verbatim** (old BACKLOG:588): "But what I will add to my lists of things to try is seeing if a lower quality
  but lower overhead int4/int8 quant can be viable. But that will need to be post very heavy trellis kernel optimization to confirm it's as good
  as it's gonna get." Status: open (user idea; cf. madpop4 / w4a4, v4 B18).
- **iceman data / storage cleanup** · old BACKLOG:984. Status: open (user).

## Closed (tested negative, superseded or stale; one line each)
- Plan to the V3 stream (uncertainty-aware solve, partial pooling, reranker retry, stop rule, D3) · old BACKLOG:5-32 · done / negative: #187, #20, #183, #203.
- A4 g128 / clip, A4 by depth, W4A4 test, iu4 kernel, trellis on the int4 grid · old BACKLOG:40-43, 60, 67, 133-139 · negative: #46, #46-03 (A4 stays out).
- Per-tensor clip ratios (A8) · old BACKLOG:44 · negative: #26 (clipping hurts A8).
- Quarter / continuous / row-by-row K · old BACKLOG:47-50 · done / negative: #36, #224 (0.16 %), #29-02, #96.
- K0 (drop a tensor / low-rank) · old BACKLOG:56-57 · stale (K0 dropped 11-01).
- Best-of-N rotation seeds · old BACKLOG:142 · negative: #41 (spread 0.5 %).
- Vocab-tiered head / embedding; trellis embedding vs Lloyd · old BACKLOG:106-107 · negative / done: #32, #35, #174.
- 3D knapsack, frontier display, speed model · old BACKLOG:97-103 · superseded (int8-only): #176-02.
- Head as slab-plan curve, refine head locally, low-budget slab heads · old BACKLOG:148-153, 568-570 · superseded: #155-#157 (uniform R16 head).
- Embedding Fisher at h0, embedding-specific QAD, trellis embedding on mad · old BACKLOG:283-291, 562-567, 728-730 · negative / stale: #119, embedding = bf16 host RAM (#174, LOG 11-13 decision).
- 27B confirmation queue rows (H_out, estimator, tile CD, gen mask, scale refits, healing, A1) · old BACKLOG:166-194 · done / dropped: #33-28, #33-29, #77, #153, #83, #85, #104, #112, #165, #81-04.
- Sibling-sequential asym writers · old BACKLOG:190, 673-686 · negative on 27B: #105 (1.0067), #111, #165-D0 (c 0.983 [0.964, 1.005]).
- Self-calibration on own sessions · old BACKLOG:207-215 · negative: #91.
- V3 prefill as IQR, f16 two-pass at 6+ bpw · old BACKLOG:198-206 · done / stale: #184, v4 B5 dropped.
- Act order inside the trellis; bf16 (row, 128) scales · old BACKLOG:221-225 · negative: #95, #102, #110 (block act order for residual readers adopted: #117).
- Σdy² as knapsack price · old BACKLOG:399 · negative as a prior: #169 (β 0).
- Faraway A1, E10 · old BACKLOG:404-414 · dropped / null: #81-04, E10.
- Hidden-state / intermediate-layer loss, block-wise QAD, MSE family · old BACKLOG:307-314, 491-492, 655-658, 861-882 · negative: qad-ideas D1-D3 (MF25-2M 0.853, MW25-2M 0.851, MJ25-2M 0.852 vs plain ~0.85).
- A8 in the QAD loop, QAD combination screen, move reranker · old BACKLOG:489-490, 716-727, 705-714, 752-756 · done / negative: qad-ideas C3, #191, #187.
- Trained 2^15 LDS codebook; trainable FFN corrector between last layer and head · old BACKLOG:465-468, 724-727 · not pursued (user 11-07 / 11-14): text in the archive file.
- Trainable codebook tables as a healing knob; table-QAD on packed CPTC · old BACKLOG:791-797, 852 · negative: #215 (value-remap ≤ 0.5 %, within noise).
- Code-changing healing (PV-tuning style), low-rank projected / second-order QAD steps, per-document gradient normalisation · old BACKLOG:809-814, 853-857 · dead: w218, #225, w234, qad-ideas A2 / A7 / A8 / A14.
- More swj fit tokens · old BACKLOG:688-692 · negative: #150 (stays 1M).
- Re-time the hash codebook; QTIP fine-tuning check · old BACKLOG:662-686 · done: #177 (mad everywhere).
- Mixed H_out; collector two-sequence pipeline (for 27B) · old BACKLOG:374-388 · stale: #115 block-diagonal H_out adopted; collector speed kept only under "Statistics collection".
- Saturation at 0.5–2 bpw · old BACKLOG:393-396 · stale (sub-1 sizes retired, TODO 11-14).
- Per-head K on ssm_qkv / attn_qg · old BACKLOG:347-348 · negative / low: ≤ 0.04 bpw (#96).
- Volunteer compute (rad-quant@home) · old BACKLOG:349-368, 435-445 · stale: shelved; donors = lent boxes (AGENTS.md).
- Pooled allocation model + anomaly finder; learn-to-rank reranker · old BACKLOG:739-756 · stale (search closed with #203; reranker #187 null).
- Proxy negatives to reconsider at 27B · old BACKLOG:419-432 · stale / done (#88, #33-22, #78-03).
- Mining-review leftovers (11-05) · old BACKLOG:270-277 · stale (consumed; kernel ideas in `design/kernel-opts.md`).
- Learned A8 clip ratios · old BACKLOG:811 · downgraded: #26.
- Low-rank-parameterised FTR (user 12-14), incl. the set-size sweep · tested #366 (rank 16) / #380 (rank 8–32, 4–32 tensors): low rank removes most long-chat harm, no typical-document gain over scales-only at 2M rows; all 8k-capped, so not a verdict on long-context FTR (TODO.md).
- RCO as the allocation gradient step (user 12-16) · tested #375, parked by the user 12-17 (no improvement on uniform K3 at T 30).
- Chained / longer tail-biting runs (#102) · tested #349: 0.9977 decode error on 19 / 19 tensors, KL not read (est. ≲ −0.2 %); the KL read is bundled into the next KTQ-V2 re-encode (v4.md).

## Speculative decoding (user 12-07)
- **Acceptance length as a standard read** for every quant candidate (c1–c8 is the typical use, with the drafter on); v4.md §1, B20.
- **Drafter quantization** (DFlash2 / MTP drafters): quantize the drafter itself (KTQ / IQ8R), measure acceptance + speed; never tried.
- **Drafter fine-tuning against the quantized trunk** (re-align the drafter to the quant's hidden states / outputs) if a recipe hurts acceptance.
- **Acceptance is corpus-dependent** (code ≫ prose / chat): every acceptance read reports per category on a fixed labelled public mix.
- **Spec decode at high concurrency** (user 12-07): is the drafter net positive or negative at c16 (and c8)? If negative, ship drafter-less
  or lighter-drafter variants / runtime-flag guidance for heavily concurrent users. First data: w310's ON / OFF factor (#299).

## Closed 12-13 — codebook research (user)
- Decode-code search (hash programs, V = 2 / V = 4, LDS tables, per-K / per-tensor tables, GF2-style indexes): nothing beats mad at equal decode cost in keptn's serving path (#343, #347, #355, #356 partial, #357). Longer state length L (decode-free, encode-time cost) remains a possible format / encoder item only if the user reopens it.
