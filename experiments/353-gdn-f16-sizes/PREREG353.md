# w353 pre-registration (written 12-12 ~3 AM CT, before any w353 number was read; the 2.50 numbers of w346 are known)

Question: is a 16-bit (f16) GDN recurrent-state cache still free on the shipped KTQ files at **4.00 and 5.00 bpw** (w346 measured only 2.50, where baseline KL is large)?
Hypothesis to check: at higher bpw the baseline KL is smaller, so the same f16 rounding noise may be a larger *relative* cost.

Files (no new quants): shipped KTQ-V1 host-embed containers `qwen3.8-27b-exl3-v3-{4.00,5.00}bpw.rad` (V1 is the only family with a 5.00 file; V1.1 stops at 4.00 and is a stretch read at 4.00).
Build: stock radiance 2.7.0 + keptn `ktq-2.7.0-r0.6.3` (w332's SDK / home on box2), TP1, bf16 KV, embedding in RAM, scheduler-run single-card jobs.

## Item 1 -- native flag (`state-cache-dtype f16` vs f32), paired per document
| pool | chunk | rule (pass = "f16 is free") |
|---|---|---|
| LD-A (29 docs, 67-205 k tokens; position bands 0-2 k, 2-8 k, 8-16 k, 16-32 k, 32-64 k, 64-128 k, 128 k+) | 2048 | HL f16 / f32 <= 1.005 |
| F-CX A (150 docs <= 16 k) | 64 (rounding every 64 tokens) | HL <= 1.005 ("typical") |
| LC-A (20 WildChat chats <= 16 k) | 2048 and 64 | HL <= 1.05 |
Stats: Hodges-Lehmann ratio + 90 % document-bootstrap CI (lib/robust_paired.py), ratio of means, docs better / worse / >= 1.5x, tail rule fires only at ratio >= 1.5 AND per-row increase > 0.5 x the pool's median document KL; absolute change per scored row next to every ratio.
Labels: **pass** = HL <= its threshold; **null / inconclusive** = HL above the threshold but the 90 % CI contains the threshold or 1.000; **negative (real, small)** = CI lower bound above the threshold; the size trend (HL and ratio of means at 2.50 / 4.00 / 5.00) is reported whichever way it goes, including "grows with bpw" if the ratios increase (the stated hypothesis) even when each point passes.
If a 5.00 LD-A read does not fit in 32 GB with the full 262,144 max-model-len, radiance's host KV pool / a shorter max-model-len with the documents that fit are used and the subset is stated.

## Item 2 -- decode-time upper bound (python trainer read path, per-token state rounding, `stateemu346.py` of w346; control = same kernel without rounding)
F-CX A, F-XC A, LC-A at **4.00** (the w214 level `lv/4.00`, the base of the release). **5.00: no trunk level exists on box2 (only the container); not built** (no new quants) -> reported as not available; 2.50 numbers are w346's.
Rule: F-CX A / F-XC A HL <= 1.005 ("typical", the brief's bar; w346 used 1.01 at 2.50), LC-A <= 1.05; same labels as above.

## Item 3 -- generation-time comparison (true decode path: radiance server, spec off, bf16 KV, one request at a time, state-cache-dtype f32 vs f16)
Prompts: the 20 LC-A chats cut at the start of the last assistant turn (text up to and including `<|im_start|>assistant\n<think>\n\n</think>\n\n`), up to 512 new tokens, per-token top-20 logprobs from the server (raw distribution).
Arms: greedy (T 0) and sampled (T 1, top_p 1, top_k 0, no penalties, seed 353 + 17 i identical for the two states), f32 vs f16 state, at V1 2.50 / 4.00 / 5.00 (the 2.50 point = w346 comparison). Control: f32 state with prefill chunk 64 (a rounding-level perturbation of the prompt state) vs f32 chunk 2048.
Measures (stated before data): (a) first-divergence position of the continuations and the share of chats whose continuation is token-identical; (b) on every position where the two arms share their context (positions up to and including the first divergence): the top-20-restricted KL(f32 || f16) of the arms' own decode-time distributions (21 bins: 20 tokens + rest; a token missing from one arm's top-20 gets that arm's 20th logprob) and the mean realized-token logprob difference, document-bootstrap CI; (c) scale = the same file's mean KL to bf16 on LC-A (the native read, f32 state, chunk 2048).
Rule: pass = mean aligned KL(f32 || f16) <= 1 % of that file's LC-A KL to bf16 (second-order: the rounding perturbation adds about that much KL; the cross term with the quantization error is mean-zero); inconclusive 1-5 %; negative > 5 %. Honest limit stated up front: this is the KL between the two arms' decode distributions, not KL to the bf16 model; a bf16 teacher over self-generated tokens needs a card pair (golden-record) and is a stretch only if a pair is free.
