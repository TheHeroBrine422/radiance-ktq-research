# Planners' own final notes (w475, #461), unedited

Their percentages are on the FIT documents or on fit documents they held back; the audit numbers are in `report.md`.

## P1: submitted P1-2, start root, claude-opus-5-6:low

RESULT: P1-2, built as root -> P1-1 -> P1-2. On the 400 fit docs KL is 0.20202 -> 0.19138 -> 0.18326: pooled -9.28 %, typical doc -8.27 %, 2 % of docs worse, every text type better.
Expect less on unseen text. On 57 docs kept out of the solves (every 7th, first 768 tokens) the two rounds gave ratios of 0.956 and 0.964, about -7.8 % combined. Those same docs picked the ridge strengths (4 values in round 1, 3 for the final norm, 4 in round 2), so even that figure is slightly optimistic. The -9.28 % includes docs used in the solves.

WHAT DID NOT WORK (probe, 50 docs not used in the fit)
- Sequential O3 svh + dt_bias on all tensors: strength 1.0 gave pooled ratio 1.004 with 62 % of docs worse. Strength 0.5 gave 0.976, but the per-doc geometric mean was 1.005 and tool calls were 8 % worse.
- Ridge suh to teacher_out (prior 0.03) followed by moment svh: 1.435 at full step, 1.152 at 0.6. One setting tried; a stronger prior or the local target was not tested.
- Final-norm Gauss-Newton (GN) on 16k rows, ridge 0.05: 1.011. With more rows and ridge 1.5 (in P1-1) it helped by about 0.3 %.

WHAT WORKED: forward-difference GN
The closed-form tools supply directions (log-gain vectors) and the real KL sets their coefficients. For each direction: perturb the live scales, rerun from that layer on cached hidden states, and record the change in final hidden state. The gradient uses the full-vocabulary (p_teacher - p_student); the Fisher uses 8 sampled tokens per row. Then one ridge solve covers all directions jointly. No autograd is used.
- Round 1 (P1-1): 97 of 486 directions measured on 32k rows before the time budget ran out: O3 and LS svh directions of down / out / o. Ridge 0.03 (the weakest tried) was best. out_proj O3 carried most of it (mean coefficient +0.45); down_proj O3 averaged about 0 with mixed signs, which fits uniform O3 failing. Then the final-norm gain.
- Round 2 (P1-2): 190 directions on 23k rows: 88 tied over 6-layer groups, then single layers of the best groups. Ridge 0.07. Largest single gains: input-side moment gains (suh) of out / o and down, then GDN v O3, and early-layer gate / z scalars. dt_bias, k / q and the scalar gains of out / down were small.

COST AND FAILURES
- Batched right-padded documents ran about 12k tokens/s, against roughly 5k/s one at a time. About 1.5 s per direction at 32k rows.
- One probe with 24k-token batches died without output (62 s lost; cause not established). 8k-token batches were fine.
- My replacement for the triangular solve was no faster.
- The first round 2 submission failed because P1-1's scales.safetensors was not found; a retry worked.
- A directory listing of the root level showed a file named kl-AUDIT.json. I did not open it, and nothing here uses it. It may be worth hiding from scripts.

NEXT
1. Stopped on card time (1.3 min left), not because gains ran out: round 2 still gave 3.6 % on held-out docs.
2. Another round on P1-2 with recomputed statistics: re-measure out / down / o O3 and xo3 per layer, and finish the unmeasured single-layer directions.
3. New directions: per-head gains on out_proj / o_proj inputs, and O3 split into boosted and shrunk channels.
4. Use fresh docs for ridge selection, since the current 57 have been used twice.
5. Token rows were not tried.

## O1a: submitted O1a-2, start root, claude-opus-5-6:high

METHOD. Gradient-free Gauss-Newton on the real KL over a small set of closed-form directions. Each direction is a log-multiplier vector on svh / suh / norm gains, from a teacher+student propagation. Its effect on the final hidden state is measured by a forward difference (perturb, rerun from its first layer, 32-48 windows x 512 tokens). Slope = dh . E^T(q-p); curvature = softmax Fisher on 32 sampled tokens per row. Coefficients: ridge solve, ridge picked by document-wise CV. Direction documents and window documents are disjoint within a round. Documents i%8==3 ("held", 50 docs, first 768 tokens) were never fitted, but were read after each step and picked the step size (1.0 vs 1.4) and the final-norm ridge, so they are lightly selected on.

RESULTS (pooled KL vs root on all 400 fit docs / held change; the 400 include fitted docs)
- Probe, 16 types x 3 depth thirds: held -7.1 %. Final-norm gain alone at root: held -0.3 to -0.6 %.
- O1a-1: stage 1, 14 types x 3 thirds: held -7.6 %. Stage 2, 9 types x 24 layers: held -8.9 % cumulative. Fit -9.11 %.
- O1a-2 (submitted): 24 finer types x 6 zones of 4 layers, ridge per type, then final-norm step (ridge 1.0). Held a further -2.0 % (0.19786 -> 0.19384), about -10.8 % vs root. Fit -11.28 % [-12.05, -10.60], typical document -10.30 %, 0 % of documents worse. All text types better; code least (-7.4 %), multilingual most (-14.8 %).
- O1a-3: 11 types x 6 shifted zones on O1a-2. Fit -0.26 % vs O1a-2, but held +0.11 % and best-quartile docs slightly worse (-8.79 vs -9.10). CV had predicted about -0.5 %. Not submitted: no sign that it generalises.

WHAT CARRIED THE GAIN (stage-1 / probe CV, each type alone)
- Strongest: O3 svh moment alignment on attention / GDN writers and readers, at about 0.3-0.5 strength in layers 8-23 jointly, less for early readers. In layers 0-7 the gate/up moment coefficient was negative (-0.3 to -0.4), so full-strength O3 everywhere looks wrong; I did not run it as a baseline.
- Next: residual-drift fits on the writers (target = teacher minus student residual after the block, svh or suh), useful at 0.1-0.35 of the fitted step alone, less jointly.
- Teacher least-squares svh on attention readers entered with a negative coefficient next to moment alignment (it shrinks noisy outputs).
- Weak: local suh refit, dt_bias shift, k_norm gain, uniform writer gains, logit-lens fits (small joint gain, large vectors).

PITFALLS
- bf16 rounding noise biases forward differences: base noise correlates with the slope, about 1e-4 to 5e-4 nats, larger for early start layers. In O1a-1 stage 2 this shows as slopes alternating with the step sign, so its per-layer coefficients are noisy; it still gained about 1.3 % on held. Rounds 2 and 3 use the mean of jittered reruns from the same start layer as base, and larger steps (rms 0.06, cap 2).
- The CV-predicted gain was below the held gain in stage 1, above it in round 3.
- Cost: about 1.2-1.4 s per direction with 48 windows; direction fits 13-28 s.

NEXT (untested ideas)
1. Redo from root with the corrected measurement throughout: coarse thirds, then 4-layer zones, skipping the noisy per-layer stage.
2. The round-3 directions are nearly exhausted; new gain needs new directions, e.g. q vs k separately, GDN gated-norm channels, or directions fitted per text type (code gained least).
3. Token-row edits were not tried: the top 100 tokens carry 18.7 % of the in-top-K KL mass, but the table is tied, so input effects need checking.
4. More window documents per round to lower coefficient noise.
Scripts: /work/wsp/r1.py, r2.py, r3.py (library lib.py / lib2.py / lib3.py).

## F1a: submitted F1a-3, start root, claude-fable-5-2:high

RESULT: F1a-3 = root -5.86 % pooled [-6.37, -5.35] on the 400 fit docs (KL 0.2020 -> 0.1902), typical doc -4.9 %, 7 % of docs worse, best quartile -3.8 %; by type: multilingual -8.2, general -5.7, math -5.5, chat -4.9, tools -2.7, code -1.0 (code barely moves in every variant). All fits used 40 spread docs (range(0,400,10), <=1500 tok); selection was done on 100 other docs (i%4==1); 360 of the 400 scored docs were never fitted. Only moment statistics + 2 strength scalars were chosen, so overfit risk is low.

STACK (scripts in /work/wsp: c1.py, c2.py, c3.py):
c1 (F1a-1, -3.42 %): compile_o3 svh, strength 0.5, all families EXCEPT mlp gate/up.
c2 (F1a-2, -5.58 %; -2.24 % vs c1): own sequential twin pass: O3 moment on the INPUT side of attention writers (suh of o_proj / out_proj) at 0.5 (-1.8 %), post_attention_layernorm moment gain at 0.5 (-0.2 %), dt_bias moment shift (-0.1 %).
c3 (F1a-3; -0.30 % vs c2): down_proj svh strength 0.5 -> 0.25 (svh * (cur/root)^-0.5).

WHAT THE PROBES SHOWED (ratios on 100 held-out docs):
- O3 svh on root: all@1.0 0.998, all@0.5 0.974, writers-only@0.5 0.979, all-but-gate/up@0.5 0.966. Full strength is too much; gate/up O3 hurts (swj owns them); up svh@0.5 on c1: +2.6 % worse.
- Anything least-squares is harmful (confirms the shrink warning): per-channel LS gain on attention-writer inputs +9.5 %, O4 ridge suh (teacher_out, prior 0.1) +6.9 %, same with output-energy-preserving svh still +4.7 %.
- Final-logit temperature: optimum is 1.00 (0.95: +3.5 %, 1.05: +2.0 %), also after O3.
- Final-norm per-channel gain by p-weighted centred LS toward teacher top-K log-probs: predicted -12 %, real +21 % (it lowers temperature; top-K proxy ignores the tail). Dead end; initial slope suggests <0.4 % at best.
- Nulls on c1: input_layernorm moment gain (+0.2 %), down_proj suh@0.5 (0.0 %), dt_bias alone (-0.14 %).
- Strength scan on c2 (exponent t on the half-strength ratio, t=+-0.5): attention-writer svh optimum t~+0.3 (gain 0.08 %), readers t~0, down t~-0.7 (0.3 %, taken at -0.5). q_norm scale of full-attention layers: x1.06 +0.7 %, x0.94 +1.7 % (optimum ~1.0).
- Head rows not tried: back-of-envelope second-order estimate of per-token bias repair for top tokens is <<1 %, and rows are tied to the input embedding.

READING: the gain is energy restoration (student branch outputs are ~2-5 % low in rms) at roughly half strength; the optimum is flat and already found per family. Remaining error is quantization noise the diagonal parameters cannot reach (span >= 0.95 everywhere).

WHAT I WOULD TRY NEXT (each likely <=0.5 %): attention-writer svh t=+0.3 and suh strength ~0.65 (parabola estimates, untested in combination); per-layer rather than per-family strengths (needs many KL reads); moments from more than 40 docs (average two passes) to cut per-channel noise; splitting gate vs up for a shrink-side test (up at negative strength); understanding why code/tool docs do not benefit (maybe category-specific moments). Root level is readable on the card at /inputs/root (used by c3). Card time left at submit: ~2.5 min, 5 fit-score calls unused.

## O1b: submitted O1b-4, start root, claude-opus-5-6:high

Chain: start -> O1b-1 -> O1b-2 -> O1b-4 (submitted). O1b-3 is a side branch.

READ THIS FIRST: O1b-4's fit number (-13.5 % vs root) is inflated, because its token rows and last-layer scales were fitted on the same 400 documents. My estimate for unseen documents is about -10 to -11 % (O1b-2's -9.1 % plus about 2 %). O1b-4 itself was never read on held-out documents. O1b-2 is much less in-sample (few coefficients, though its patterns and ridge used fit documents).

Method: forward passes and closed-form solves only. Output-side slopes were computed analytically at the head / last MLP; deeper layers used measured responses.

1) O1b-1 (-8.0 %, 3 % of docs worse). Directions per tensor: O3 pattern (svh / suh), LS pattern, uniform gain, gate gain, z gain, dt shift, q_norm gain. Change one direction, run forward from that layer, record the change in top-64 log-probs, then solve all strengths jointly by ridge in the Fisher metric. Layers 0-10 alone gave -3.65 % on 100 held-out docs (median -3.2 %, 5 % worse), with x0.6 giving -2.65 %. Consistent signs in layers 0-10: gate and z gains up (about +0.2 to +0.5 of a 5 % step), o/out svh O3 pattern at about +0.25, down O3 pattern slightly NEGATIVE. A shared strength near 1 (plain O3) was not supported; the best shared strengths were 0.04-0.22. The o.in pattern (O3 on suh of o/out_proj) was the most useful second-tier direction, about +0.3 in layers 0-13.

2) O1b-2 (-1.2 % more). Per-channel ridge for all writer / MLP scales of layers 5-23, carried back through a mean response map measured with one randomly perturbed forward pass per writer; strengths solved on 32 docs outside the ridge fit. Only layer 23 clearly earned weight (0.2-0.5); layers 5-22 were near 0.

3) O1b-4 (-4.8 % more on fit docs, mostly in-sample). Joint ridge on 23.mlp gate/up/down svh + final norm (mu 1.5e-3), then 2,000 token rows by reweighted ridge softmax regression (t 8e-3, median row change 1 %). Held-out evidence comes from the same procedure on other bases:
- on O1b-1, 83k fit rows: scales -1.3 %, with rows -2.8 % (last-stage read); a real full forward including the input side gave -2.6 %, while fit rows showed -15 %.
- on O1b-3's base, about 150k fit rows: scales -0.46 %, with rows -2.17 %, median doc -2.9 %, 12 % of docs worse.
mu and t for O1b-4 were set by judgement between those tests, not tuned on it.

What failed: O1b-3's step-length correction per layer and tensor group. It predicted a gain but raised KL on its own check block from 0.2024 to 0.2052 (+1.4 %). I subtracted the rounding noise from the curvature, which left it near-singular, and many coefficients hit the clamp. I dropped it for that reason, not because of the fit score (O1b-3 -13.3 %, O1b-4 -13.5 %, not a meaningful difference given both are in-sample).

Pitfall: bf16 rounding moves the logits by about 0.0009 nats in the Fisher metric for ANY change, however small. This makes small directions look like they have slope and curvature, and probably shrank the strengths in steps 1 and 2. The 0.6 / 1.0 pair in step 1 suggests a best factor near 1.4 (a two-point extrapolation, untested).

Weak spots: tool calls improved least (-5.3 %, wide interval). Token rows also change the input embedding; the one real check cost about 0.15 %. The last fit used only the first 384 tokens of each document, so late positions are under-represented.

Next: (a) test O1b-1's change scaled by 1.2-1.5 on held-out docs; (b) repeat step 1 with larger steps, averaged baselines and mild noise correction, checking real KL before accepting; (c) per-head gains for z, out_proj suh and dt in layers 0-10; (d) refit the token rows last, on full-length documents, keeping a held-out fold for the final read.

Budget: 4 of 8 fit-score calls, all 20 card-minutes.

## O2a: submitted O2a-3, start O1a-2, claude-opus-5-6:high

HOW TO READ THE NUMBERS. Documents i%8==3 ("held", 50 docs, first 768 tokens) were in no fit, but they picked settings and step sizes, so they are lightly selected on. The 400-doc fit score contains the 350 fitted docs and overstates token-row edits badly. Use held for what to expect.

RESULTS (fit score vs root / held change)
- start: -11.28 %.
- O2a-1 (on start): -11.58 %; held 0.19394 -> 0.19374 (-0.10 %; -0.33 % vs start on the 400).
- O2a-2 (on O2a-1): -12.53 %, but held only -0.27 %, 39 % of held docs worse, tool calls -9.85 -> -7.09 %. Overfit, dropped.
- O2a-3 (on O2a-1, submitted): -13.21 %, typical doc -12.08 %, 0 % of docs worse. Held -0.90 % vs O2a-1 (median doc -0.68 %, 29 % of held docs worse), the best of 6 settings. So expect about 1 % better than start on unseen text, roughly -11.6 % vs root on held, not the -2.2 % vs start that the fit score shows. Tool calls slightly worse than O2a-1 (-9.46 vs -9.85), although most of those docs are in the fit.

WHAT I DID
1. Lens probe: linear response of the final residual to a writer's output, measured by noise injection, used for per-channel Gauss-Newton on svh / suh. Usable late (R2 0.67 for one layer-21 step, 0.17 at layer 16), useless at layers 3 and 10 (R2 <= 0). Per-channel steps fitted on 20 docs overfit unless the ridge is >= 10.
2. O2a-1: this step for layers 17-23 (writers svh / suh, gates, input norms), 350 docs, ridge by document-wise CV, step cut when held got worse. The held brake fired in 5 of 7 layers. Late per-channel scales are close to exhausted. Final-norm refit: CV found no gain.
3. Token rows, input side. The token identity explains about 40 % of the held error energy after layer 0, 23 % after layer 1, 16 % after layer 2. Adding the raw mean error to the row fails (tied +17 % KL at half step): the embedding-to-layer-0 response is not the identity, and the tied head row pays. What works: solve through a measured embedding -> layer-0 lens (R2 0.34), with a penalty 0.25 D'CD for the head row (C = second moment of the final hidden states), 3 damped fixed-point steps, then half of the step. Full steps lower the drift further but gain less KL. Depth 2 was worse than depth 1.
4. O2a-3 adds synthetic samples (random tokens put into 15 % of the positions of real contexts, weight 0.4; layer 0 needs no gold KL) and rows for 12,000 tokens the teacher predicts often but that never occur in the fit docs. Held coverage 85.7 -> 89.6 % of positions. The difference to natural samples only is small: -0.90 vs -0.80 %, within noise.

WHAT FAILED
- Following the head row's own KL slope per token: held KL +220 % to +12,000 %. I did not isolate the cause; my guess is too few rows per token for 1,024 free directions under a weak prior. A low-dimensional version is untested; a pure per-token bias looks too small to matter from the diagnosis's over / under numbers.

PRACTICAL
- 44k edited rows make the scoring read slower (about 100 s instead of 75 s).
- Pack in lib.py must build layer kwargs per use; the cache object otherwise keeps every layer's k / v and runs out of card memory.

NEXT
- Token rows with many more synthetic samples and wider vocabulary; check tool calls and code on held docs separately.
- Refit layer 0 / 1 scales after the row edit, since their inputs changed (not done).
- Early layers create most of the error, but the linear lens does not reach them; that needs directly measured directions as in the previous round.
Scripts in /work/wsp: s1.py, s2.py, s3.py, p1-p3.py (libraries lib.py to lib5.py).

## F1b: submitted F1b-5, start root, claude-fable-5-2:high

SUBMITTED F1b-5 (chain start -> F1b-1 -> F1b-2 -> F1b-4 -> F1b-5). Fit reading: KL 0.18148, pooled -10.16 % vs root, but that is largely in-sample for the row edits. My honest estimate for unseen documents is about -6.5 to -7 % (F1b-2 about -5 %, then held-out factors 0.987 and 0.992).

Protocol throughout: directions/fits on one set of fit docs, strengths chosen by real KL on disjoint docs (EV = docs i%6==3, plus code/tools docs with i%6 in 4,5; 97 docs). From round 2 on the objective was J = half pooled KL ratio + half mean per-document ratio. Scripts in /work/wsp: p1 (probe), p2, p3, p4, p5, p6.

What worked
1. F1b-1 (p2.py): per-channel moment directions (log rms teacher/student, from one twin pass over 67 docs), centred per tensor, with one strength per family picked by greedy line search. Chosen: down_proj suh 0.25, out_proj/o_proj suh 0.62, q/k/v + in_proj_qkv svh 0.6 (uncentred), writer svh 0.27. Fit pooled -5.08 %, but code +0.8 % and tool calls +4.5 %.
2. F1b-2 (p3.py): round 1's out/o_proj suh edit scaled back by a factor 0.4 in log space (r_uo = -0.6). Pooled unchanged (-5.01 %), but code -1.2 %, tools +0.2 %, documents worse 16 % -> 9 %. All other group-balanced second-round moment directions were null (within 0.1 %).
3. F1b-4 (p5.py): weighted ridge of the 128 most probable tokens' table rows toward the teacher's logit (target = logit move bringing p_s(v) to p_t(v), weight p(1-p), clipped ±4; out-of-top-K rows only pushed down to the K-th probability). Fitted on 305 docs, prior 3 × mean diag of the Gram, s=1. Held-out: pooled 0.987, tools 1.02 (about 11 docs, noisy). Fit: -7.36 %.
4. F1b-5 (p6.py): same ridge for the next 890 tokens (ranks 129-1024 by teacher mass), prior 10, s=0.6. Held-out: pooled 0.992, J 0.988, 20 % of docs worse, tools 0.93, multilingual 0.998. In-sample gain was 3 %, so the overfit gap is large here; the held-out gain is small but positive in every group.

What did not work
- Per-tensor mean gain (uniform up-scaling by the moment gap): +0.9 % worse at s=1, null at 0.5. Only the centred per-channel part helps.
- Least-squares gains (svh or suh toward teacher): worse (shrink accumulates), also at half strength.
- Full-strength moment matching: overshoots; best strengths were 0.25-0.6.
- dt_bias moment shift: null. input_layernorm / post_attention_layernorm moment gains: null to slightly worse. gate svh, in_proj_z svh, q_norm temperature, final-norm scalar: null.
- Anti-shrink (-log correlation) directions on writer svh/suh: null.
- Final-norm per-channel gain by p-weighted ridge to teacher log-probs: +4 % worse at s=1, +0.3 % at 0.5; rejected.
- Row ridge with weak prior (0.3, fitted on 150 docs, F1b-3): needed s=0.5 and held-out gain was only 0.6 %. Priors 1 and 30 were worse than 3-10 for the top 128; s=1.5 overshoots.

What I would try next (not done; card time ran out at 1.9 minutes left)
- Refit the row ridge on all 400 docs with the chosen priors (3 for the top 128, 10 for the rest, s=0.6-1.0): more data should close part of the overfit gap, but cannot be verified in-session.
- Rarer tokens need stronger priors or a low-rank shared correction (one shared delta in hidden space per token cluster) instead of free 1024-dim rows.
- Tool calls and code are the weakest groups (few docs, noisy). A per-group check with more held-out tool docs would be worth it before extending the row edits.
- A second moment round after the row edits was not tested; round 2 suggested the moment families are exhausted.

## O1c: submitted O1c-4, start root, claude-opus-5-6:high

READ FIRST: O1c-4's fit-set score (-17.1 % pooled, typical doc -16.9 %) is INFLATED. Its table step fits a 1M-parameter matrix on 320 of the 400 fit documents. Honest estimate, from 40 documents (index % 10 == 3, first 1,024 tokens) never used in any fit or strength/ridge selection: KL 0.20392 -> 0.18405, about -9.7 % total (O1c-1 -3.3 %, O1c-2 -6.9 % cumulative, table step a further -3.1 %). Expect roughly -8 to -11 % on unseen text, not -17 %. These documents were also watched while I chose between designs, so slight optimism remains.

Chain: start -> O1c-1 -> O1c-2 -> O1c-4 (O1c-3 is a discarded sibling of O1c-4).

O1c-1 (fit -3.97 %): ridge of writer svh/suh (down_proj, out/o_proj) and gate svh toward the head's residual g=(q-p)W with sampled Fisher curvature. Pulled back through a mean linear map per layer (regression on random finite perturbations). Group strengths solved jointly from real forward differences on separate documents. The maps have R2 0.94 at L23, 0.27 at L16, about 0 below L14, so early-layer directions are weak. Solved strengths were small (0-0.5): the families overlap strongly.

O1c-2 (fit -7.59 %, -3.77 % vs O1c-1): moment alignment (teacher/student rms) of all svh families, input norm and dt_bias, with strengths per family x depth band solved jointly. Held-out ratio 0.970 for this stage. Useful: qkv svh (0.3-0.5), out/o_proj svh (0.2-0.4), some z and late input norm. Gate/up/down alignment and dt_bias: about nothing. A second writer-ridge round (160 docs, sequential, residual absorbed) added only about 0.4-0.7 %: the diagonal gains look nearly exhausted with these methods.

O1c-3 (fit -14.1 %, held-out table step 0.9738): full-rank correction of the final hidden state h' = h(I+A), written into token rows as w' = w(I+A)^T. Matrix ridge in the head's Fisher metric (preconditioned CG, 12 iterations), with a penalty on the tied input-embedding change. 207k scored rows, 16k token rows.

O1c-4 (held-out table step 0.9695): the same from O1c-2, with documents up to 2,560 tokens (306k rows) and 32k token rows. Ridge picked on 40 other documents (index % 10 == 7): relative lambda 14 / 7 / 3.5 gave 0.9711 / 0.9673 / 0.9705. Relative to O1c-2, 15 % of the 40 held-out documents got worse in this step; none of the 400 fit documents is worse than root, but most of those were fitted. By type the held-out table step helps everywhere (tools and chat most, but very few documents; multilingual and math least, about -2 %).

Did not work: per-layer strengths for qkv/out/z alignment (54 directions) had a cross-validated gain of +0.00002, so they were not applied; those 66 s of card time bought nothing. Weaker or stronger input penalty (x0.2, x5) did not beat x1.

Caveats: the tie costs part of the gain (head only 0.9613 vs 0.9673 with the input change, on the selection documents). Rows outside the 32k are uncorrected; in O1c-3 correcting all rows was about 0.1-0.5 % better, but the loader's per-document row lookup makes that slow. Tokens rare in the fit text (other languages) are the least covered.

Next: (1) more text for A: going from 207k to 306k rows improved held-out, and the train/held-out gap is still large; (2) a second Gauss-Newton step on A using fresh documents, not the fitted ones; (3) a low-rank or better-shaped prior on A to cut variance; (4) better pull-back maps for layers below 14 (position- or gate-dependent), since the mean map carries no signal there. Not tested: suh of qkv/gate/up, q_norm/k_norm, token-specific row fits. Judge any step after the table edit on documents outside its fit; the 400-document score can no longer rank candidates.

## L1a: submitted L1a-2, start root, claude-opus-5-6:low

RESULT: L1a-2, KL 0.20201 -> 0.19143 on the 400 fit docs (-5.24 % [-5.91, -4.63], typical doc -4.35 %, 7 % of docs worse). This is optimistic: most of those docs were used in a fit. The cleaner number is for its parent L1a-1 on 50 docs that entered no fit (indices 7, 15, 23, ..., first 1,000 tokens): pooled -4.1 %, median -3.6 %, 12 % of docs worse. Expect about -4 % on unseen text. Tool calls are flat (-0.1 +- 1.5 %); multilingual gains most (-8.4 %).

STEPS IN THE CANDIDATE
1. compile_o3 svh on all tensors (sequential, teacher moments, 50 docs x 1,200), then interpolated to HALF of the full solution. Clean docs: ratio 0.978.
2. Output fit (own closed form): Gauss-Newton weighted least squares on the logits, with sampled Fisher vectors (S=2) and the exact teacher-minus-student residual. Parameters: final norm gain, 23.mlp.down_proj svh and suh (5,632 in total). 250 docs, relative ridge 0.2 chosen on 50 of them. Clean docs: 0.978 -> 0.959. Steps 1 and 2 add up almost fully.
3. A second Gauss-Newton step of the same fit from L1a-1 on 150 docs (100 of them new), ridge 3.2. This is close to nothing: predicted -0.00009 nats on docs 7, 15, ..., which were used to choose this ridge, so they are no longer untouched for L1a-2. Fit docs -0.14 % vs L1a-1. I chose L1a-2 over L1a-1 on this thin evidence; the two are practically equal.

WHAT DID NOT WORK (100 docs, index 3 mod 4, first 1,000 tokens)
- O3 svh at full strength: ratio 1.006, median 1.017. Only 0.5 and 1.0 were read; a parabola through them puts the optimum near 0.47.
- Ridge suh toward teacher_out (prior 0.1) in every linear, then svh moment alignment: 1.37 at full strength, 1.08 at half. Per-layer drift was also higher than with O3 alone in the middle layers. Only this one prior was tried.
- Output fit alone from the root: 0.976 (ridge 0.3).
- Finite-difference fit of per-tensor coefficients (O3 direction and uniform gain, late layers first, dt_bias): 35 directions, layers 21-23 only, took 210 s of card time and predicted only -0.0007 nats in 4-fold cross-validation. That run hit the 480 s limit before the coefficients were applied, so their real KL was never read. Layers below 21 are untested.

BUDGET NOTE: that timed-out run cost 480 s and stored nothing. 2 of 8 fit-score calls were used; card time was the binding limit.

LIMITS OF THE EVIDENCE
- The output fit overfits: predicted -0.0069 on fit docs vs -0.0044 on held-out docs at ridge 0.2. In step 3 every ridge below 1.6 predicted harm on held-out docs. Another pass on the same parameters is unlikely to help.
- Setting choices (O3 strength, ridge) were made on fit-slice docs. Few settings were compared, so selection bias should be small.

NEXT
- O3 strength per layer band or per family (early / middle / late; writers vs readers) instead of a global 0.5; each read costs about 5 s on 50 docs once the direction is known. Not tried.
- The same logit-level weighted fit for the block-22 / 23 writers (23.self_attn.o_proj svh, 22.mlp.down_proj svh), with the effect passed through the last block by finite differences on random groups of channels, with a strong ridge.
- dt_bias alignment on its own and token-row edits were not tested. Token rows are tied to the input embedding, so I would expect them to be risky.
- Tool calls did not improve; check whether step 1 or step 2 holds them back.


## L1b: submitted L1b-4, start root, claude-opus-5-6:low

RESULT: L1b-4, fit KL 0.20201 -> 0.18234, pooled -9.74 % [-10.38, -9.13], typical doc -8.76 %, 2 % of docs worse, every text type better (tool calls weakest, -5.1 ± 2.6 %, 23 docs). These are fit-set numbers. Docs 3,11,19,... (every 8th, first 1,024 tokens) were kept out of all solves, but step sizes / accept decisions were read on them, so they are lightly selected on. Expect somewhat less on unseen text.

Chain (each on the previous one; vs root):
- L1b-1 -5.49 %: finite-difference Gauss-Newton (gn.py). Parameters = strengths of blocks, not channels: per-layer log-gain of out / down / gate svh, GDN z, attention q (carries the output gate), dt_bias shift, plus moment-alignment shape directions. Each is perturbed once, layers re-run from a cached input (~1.35 s each at 22k tokens), logit changes over teacher top-64 + tail recorded, one ridge solve in the Fisher metric, ridge by 5-fold doc CV. 179 parameters. CV -7.2 %, held-out read -5.5 %.
- L1b-2 -6.02 %: least squares on upper writers' suh (22.down, 23.o + 22.out, 21.down), treating later layers as identity. Only -0.56 %.
- L1b-3 -9.09 %: Fisher-weighted least squares of the output distribution in final-norm gain + 23.mlp.down suh (4,608 parameters, 184k rows, FULL vocabulary softmax, sampled tail curvature, ridge 1e-3). CV -2.9 %, held-out read -2.85 %. Best value for card time. Then 23.o + 22.out suh: another ~-0.2 %.
- L1b-4 -9.74 %: second Gauss-Newton round, 131 new parameters (input moment alignment of out / down suh, q_norm gain, GDN input-norm gain, gate / up shapes, LS shape of out svh), step 0.6. CV -1.5 %, held-out read -0.5 %: diminishing.

Method note: no autograd was used. The output-layer solve does use the analytic softmax residual and Fisher matrix (q - p, diag q - qq^T) as normal equations, i.e. one hand-derived Newton step at the last layer. I read this as an allowed closed-form solve; flagging it in case the rule is meant more strictly. L1b-1 involves no analytic derivative through the network, only of the KL in the logits.

What did not work (48 held-out docs, pooled ratio vs root):
- compile_o3 svh all layers: x0.5 0.981, x1.0 1.004 (overshoots). dt_bias O3: 0.999.
- compile_o4_diag teacher_out: svh 1.20, suh 1.12 (half) / 1.43 (full): shrinkage accumulates.
- The last-layer solve with a 16k-token vocabulary subset: CV said -4 %, reality +12.7 %, most likely because the solve could not see tokens outside the subset gaining probability. Always use the full vocabulary there. gn.py still uses the 16k subset; probably part of its CV-vs-read gap.
- 20.mlp.down via direct path: no gain. 22.down / 21.down: ~0.1 % each.

Diagnosis: residual writers want slightly LOWER gain (down / out -2 to -5 %), gates and GDN z slightly HIGHER (+2 to +6 %), attention gate of layer 23 +9 %. So plain moment alignment has the wrong sign on the writers' overall level; its shape is useful at ~0.3-0.5 strength mainly on out_proj.

Next, with more card time:
1. Repeat the final-norm + 23.down solve on L1b-4 (upstream moved) and add 23.down svh.
2. Per-channel solves for layers 21-23 with a measured, not identity, map from the residual to the final state.
3. Gauss-Newton with 60k+ tokens and full vocabulary; finer blocks (per-head o_proj / out_proj gains, per-head dt_bias).
4. Token rows were not touched.
Card time was the binding limit (0.7 min left).

## O2b: submitted O2b-1, start O1b-4, claude-opus-5-6:high

READ FIRST: O2b-1's fit number (-22.8 % vs root, -10.8 % vs start) is mostly in-sample. Its token rows were fitted on the same 400 documents. Honest evidence is the fold with docs i%4==0 left out of the fits.

Held-out fold (100 docs, first 1,536 tokens):
- start scales + ORIGINAL token rows: 0.19589
- + trunk edit: 0.19354 (-1.2 %)
- + rows fitted on the other 300 docs, tied, input side included: 0.18877 (-3.6 % in total; rows step -2.5 %, median doc -2.9 %, 14 % of docs worse than after the trunk edit)

This is slightly optimistic: trunk strength (0.85, interpolated from reads at 1.0 / 1.6) and the row prior were picked on this fold, and the start's last-layer scales / final norm had seen these docs. The previous round's row recipe gave about -1.4 % held-out, so I expect roughly 2 % better than the start level on unseen text, and roughly -12 to -13 % vs root (an estimate, not measured). The submitted rows were refitted on all 400 docs; that exact version has no held-out read.

What is in O2b-1 (one fit-score call):
1) Trunk: 116 directions, log-prob responses measured on 56 docs x 512 tokens (none from the held fold), joint ridge solve. New: CENTRED least-squares reliability patterns log(<xt xs>/<xs xs>) on input / post-attention norm gains and on suh of down_proj and o/out_proj, all layers. Also O3 / uniform / gate / z gains in layers 0-3. Baselines averaged over two passes with re-rolled rounding, rounding noise partly subtracted. Cross-half prediction was -2.8 % of the block KL; the real held-out gain was -1.05 % at strength 1.0 and -0.29 % at 1.6. The quadratic model overpredicts, so always check real KL. Most useful by leave-out: o.inL, down.inL.
2) Token rows, refitted from the original table (the start's 2,000 rows are replaced): 3,500 rows, all 457k scored rows at full length, one Newton step with CG. Prior over tokens = independent + shared through cosine similarity of the original rows (t 1.2e-2, shared 10). An input-side quadratic makes each row also cancel layer 0's mean error on that token.
3) About 49k other rows (seen or id < 40,000): input-side correction only, closed form with a head penalty, strength 0.3.

Held-out comparisons (rows, head only unless noted):
- independent prior t 8e-3 -1.72 %, t 3e-3 -2.10 %; shared (3e-2, 30) -2.20 %; shared (3e-2, 100) -1.16 %
- tied, input term 0 / 0.3 / 1.0: -1.66 / -1.91 / -2.06 %; still improving at 1.0, larger untested
- + other rows: -2.49 %, median -3.47 %

Diagnosis: about 77 % of layer 0's error is determined by token identity, falling to 35 % after layer 3. Cancelling it through the table is worth little: at most about -0.9 % with the head unchanged, less once tied. Targets after layers 2 or 4 were worse than after layer 1.

What failed: one shared 1024 x 1024 map of the final state applied to all rows. Least squares cut the held state error from 0.149 to 0.126 but raised KL by 15-23 %; half way gave +1.3 %. My Kronecker-factored KL steps blew up (KL above 1), so a properly solved shared map is untested.

Next, by expected value:
(a) finish the trunk directions: 196 of 312 were not reached (o.P / down.P / gate.U / z.U above layer 3, all of inP, q.L, qkv.L, v.U); passes cost 2.1 s each. Use more docs, line-search real KL on held docs.
(b) input term 2-3 and 6,000+ rows, checked on a held fold.
(c) row-fit weighting per document, to lower the share of docs that get worse.
Refit rows last, from the original table, after any trunk change.

Practical: many edited rows slow model.embed, so KL reads take longer. Scripts read m.head[ids] instead.

Budget used: 1 of 8 fit-score calls, about 16.6 of 20 card-minutes. The remaining 3.4 minutes would not cover another refit plus its read.

## O2c: submitted O2c-1, start O1c-4, claude-opus-5-6:high

READ FIRST: O2c-1's fit score (-19.4 % vs root) is still inflated by the start level's table step A, which was fitted on 320 of these 400 documents. The previous planner's held-out estimate for the start level is about -9.7 %. My step adds -2.81 % [-3.26, -2.37] pooled on all 400 documents, -1.86 % for the typical document. It uses no teacher logits, so I expect most of it to hold. My rough guess for unseen text is -11 to -13 % vs root.

WHAT O2c-1 IS: layer 0 is the most damaging layer. On the 8 CPU documents with the original token table, swapping in the teacher's layer 0 took KL from 0.188 to 0.159. Subtracting only the per-token mean of its error took it to 0.171. So each token row gets its own delta: argmin c0*E|student_layer0(row+delta) - teacher_layer0(original row)|^2 + 1/2 delta' C delta. C is the second moment of the final hidden state, weighted by 1-sum(q^2), i.e. the cost on the tied head row. The solve is one damped Gauss-Newton step per token, with a finite-difference Jacobian at the token's own position, 4 context windows of 15 tokens, and the step size chosen on the true cost. c0 = 0.25 nats per unit error, about 6 ms per token. It covers 45,816 rows, ordered by expected use, without the 2,048 most used; 15,200 of them never occur in the fit documents. Layer-0 error on these rows falls by about half.

PROBES of this step on 52 documents (index % 10 == 3 plus 12 from == 7), not used for its contexts or C, but used to choose its settings:
- 5,736 rarer tokens (37 % of positions), c0 0.395: input only 0.952, head only 1.016, tied 0.967; the same delta halved 0.965.
- First 2,600 of these, c0 0.2: 0.984. The least frequent tokens seem to gain most per position.
- Matching the output of layer 1 instead (K=2): 0.989, or 0.987 at 0.6 scale. No better, twice the time.
- 2,048 most used tokens: c0 0.38 gave 1.003 tied (80 documents), c0 0.12 gave 0.999. Left out.
c0 = 0.25 is an interpolation; it was not tested itself.

DID NOT WORK:
- More data for A: refit from the original table on 306k fit rows plus 246k rows of text sampled from the bf16 teacher (62 s per 123k rows). Held-out table step 0.9718, against 0.9695 for the existing A, same documents. Gradients of real and sampled rows had cosine 0.48. I did not run a fit-only control in the same script.
- Token-specific head rows on top of A (ridge, 4 strengths): 0.9697 on held-out documents. No gain over the existing A.
- Plain fixed-point iteration for the layer-0 deltas diverges, and an analytic MLP-only Jacobian made the error worse. The Jacobian must include the GDN part.

CAVEATS: probe differences of about 0.3 % are noise. Some single types got slightly worse in probes (encyclopedic 1.005 at full strength; tools 1.010 at half strength, few documents). On the fit set, tool calls went from -18.8 % to -17.5 % vs root. The table overlay now has more rows, so the loader's per-document lookup is slower.

NEXT:
1. Tune c0 or a global scale of the deltas (try 0.5-0.8), perhaps by token frequency.
2. Cover the remaining rows; cost is only card time.
3. Refit A on all 400 documents on top of these rows, with a held-out check first. A's own effect on the input costs about 1 % (head only 0.958-0.960, tied 0.970-0.974).
4. A better error metric than the isotropic one for layer 0: on frequent tokens the real gain was about a third of what the energy predicted.
Scales, norms and dt_bias were not touched this round.

## L1c: submitted L1c-2, start root, claude-opus-5-6:low

Result (400 fit docs, vs root 0.20201): L1c-1 0.19316 (-4.38 %), L1c-2 stacked on it 0.18746 (-7.20 %; typical doc -6.92 %, 3 % of docs worse, best quartile -5.87 %; every text type improves, tool calls least at -3.98 %). 
Honest held-out read: every fourth doc (100 docs, first 384 tokens) was never used in a fit; only the step size (2 choices per stage) was picked on it. There: 0.22778 -> 0.21911 -> 0.21410, about -6.0 %. Expect hidden result nearer 6 % than 7 %. All fits used only the first 384-512 tokens of docs; the full-length 400-doc read still held up.

WHAT FAILED (probe, 48 fit docs, 100 other docs): activation-space targets on all linears. Moment svh toward teacher_out + dt_bias: +1.4 % KL. Ridge suh toward teacher_out (prior .1) + moment svh + dt: +35 %. Same with half local target: +7 %. Lower residual drift is not lower KL here; do not repeat these.

WHAT WORKED: use closed forms only as proposals of directions, and set amplitudes in the real KL metric without autograd.
1. g1.py (L1c-1). Per layer about 10 directions: scalar gains of the residual writers, local ridge suh, logit-lens svh, moment svh, gate scalar, norm gains, dt. For each: one forward from that layer with cached inputs, giving the change dh of the final normalised state. Gradient = softmax residual through the head dot dh; curvature = Fisher on 24 top + 8 sampled tail tokens. Ridge Gauss-Newton over all directions, ridge picked by 3-fold CV over docs. 176 of 288 directions fitted in the time (early-layer gate / norm / dt and all moment directions unmeasured). Held-out -3.0 %. Clear pattern: attention o_proj wants shrinking (layers 7, 19, 15, 11 by about 8, 5, 3, 2 %).
2. Same script, closed-form Gauss-Newton of final-norm gain + layer-23 down_proj svh (2,048 parameters, exact at this stage) on 300 docs: a further 0.8 % held-out.
3. g2.py (L1c-2). Mean same-position linear map from the residual after layer l to the final state, regressed on injected noise (forward only; explains 85-97 % of the response at layers 22-23, 60 % at 19, 10-15 % at early layers). Through it, svh and suh of both writers are ridge-fitted in the KL metric on 225 docs, then amplitudes via step 1's Gauss-Newton on 75 separate docs, plus the gate scalars of layers 0-15. Held-out -2.3 %. Best families by solo gain: gate scalars (positive for layers 0-7, negative for 8-11), down_proj suh (coefficients .15-.3, consistently positive for layers 13-23), out_proj suh. The svh directions of this kind were mostly useless (negative coefficients).

Method caveat: the last-stage and lens steps use an analytic residual (p_student - p_teacher) through the head, and a noise-regressed map for deeper layers. No autograd or backward pass was used, but these are gradient-like quantities computed from forward passes; judge accordingly if comparing against strictly activation-matching methods.

NEXT: 1.0 card minute remained, too little for another scored run (about 75 s). (a) Repeat step 3 from L1c-2: down_proj / out_proj suh only, since CV gains were still positive, with directions from more docs and longer contexts. (b) Measure what was skipped: innorm / postnorm gains and dt of layers 0-15, per-head o_proj suh blocks, up_proj scalars. (c) Split down_proj suh directions into 2-4 channel groups to give Gauss-Newton more freedom. (d) Repeat the last-stage solve after that. (e) Frequent-token rows (' and' under-, '.' over-predicted) untouched. Cost: one direction is about 1.2 s on 23k scored rows.
