# item 1 pre-registration (w346, written 12-11 ~7:20 AM CT; the LC-A f16 vs f32 @2048 read was already seen: HL 1.0009 [0.998, 1.005], null)

Question: can the GDN recurrent-state cache be stored in 16 bits (f16 / bf16) instead of f32 without hurting quality, and what does it free?
Arms (shipped KTQ-V1 2.50, host-emb, bf16 KV; reads on half A only; paired per-document Hodges-Lehmann ratio arm / control, 90 % document bootstrap, the 12-10 tail rule: a document counts only at ratio ≥ 1.5 AND a per-row KL increase > 0.5 × the pool's median document KL):
  N1  radiance native `state-cache-dtype: f16` vs f32 (control), prefill chunk 2048 (rounded once per 2048 tokens) and 64 (the minimum chunk: every 64 tokens), on LC-A, F-CX A (cxA), F-XC A (xcA); LD-A at chunk 2048 (box2, 2 reads).
  N2  python trainer read path with the GDN recurrence replaced by a per-token recurrence (FLA kernel, state rounded to f16 / bf16 after EVERY token and at every stored segment state), control = the same kernel without rounding, on cxA, xcA, lcA (box2).
Rule per arm (pass = "a 16-bit state is free"):  LD-A HL ≤ 1.005 and CI upper ≤ 1.01;  LC-A HL ≤ 1.05;  cxA / xcA HL ≤ 1.01;  tail rule fires on ≤ 1 document per pool;  and the position trend (bands) shows no growth with context
(ratio of means in the 32k-64k, 64k-128k, 128k+ bands ≤ 1.01).
Reading: the native chunk-2048 arm is the production prefill; chunk 64 is the nearest radiance can do to a decode-time rounding; N2 per-token is the decode-time upper bound (every generated token stores the state).
Not tested (listed): fp8 state (needs a kernel change and a per-head scale); an f16 state with the speculative `per_candidate` form (not served by keptn's build: it uses the anchor form).
