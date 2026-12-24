# 461: AUTO's coarse stage on the 27B, rules written before any read of it (w475, 12-23; approved by the user)

**Question.** Does AUTO (closed forms propose directions, forward passes measure them, one ridge solve sets the strengths) improve the confirmed #462 recipe r13g05 on the 27B at K 2.5?
**Start:** w438's K 2.5 root codes (seed 0) with r13g05's scales. Only suh / svh, input and post-attention norm gains and the final norm gain may change. Codes, size and speed stay. No token rows, no fit to the head's output.
**Tool:** `ktqar/wsp/auto.py`, `tools/auto/run_auto27.py` (`wip/w475-planner`). One round, 3 depth zones, 74 directions, settings as on the 0.8B. Directions layer by layer; the served head (K 2.75) and GDN a / b in the student.
**Two changes against the 0.8B's runs:** the held-back documents choose by the **typical document**, not by pooled KL (user rule); batches of 4,096 tokens and offload to host memory, for space only.

**Documents** (`mkslice475.py`, seed 4750; from kl464B's general texts, corrected mask)
| slice | what | use |
|---|---|---|
| FIT | 400 texts, first 1,024 tokens | 100 held back by the tool (by text type; they choose ridge x1 / x4 and step 0.7 / 1 / 1.4, or no change), 56 for the directions, 48 windows of 512 for the slopes |
| JUDGE | 400 others, first 4,096 tokens, 471,175 scored | read once an arm |
| TOOLS | `own-tools-judge1` (49 documents) + 40 of `own-agent-judge1`'s 100, 40 sessions, 20,655 scored | read once an arm |
- 40 instead of 100 agent turns: the whole pack is 1.09M tokens and would cost about 25 card-min for two arms.
- kl464B's earlier use: the confirmation of r13g05, which had been chosen before. JUDGE's KL was read there for root and r13g05, never for anything AUTO makes. The texts are part of the encoder's calibration set.
- 7 texts that share 10 % or more with a JUDGE text were left out of FIT. w500's A27 and C27 stay unread.

**Reader of the judge:** radiance, int8 activations, bf16 KV. AUTO itself measures in PyTorch with bf16 activations.
**Arms:** r13g05 and AUTO on JUDGE + TOOLS, then the root (codes + standard swj) on JUDGE if at most 82 card-min are used.

**Stop rules**
1. After 4 layers of the direction pass: whole job projected above 90 card-min (direction pass projected + 60 min for the rest) = stop.
2. Held-back typical gain over r13g05 smaller than 1 % = no judge read; report the measured slopes and say whether there is little to gain or something is wrong.
3. No second round and no other encode without the lead.

**Verdict** (AUTO over r13g05)
- **Pass:** typical JUDGE document below 0 with its 95 % interval below 0, and at least 0.4 % (one swj refit alone moves the 27B by ~0.2 %); p99.9 of the per-token KL not clearly worse (interval above 0); tools not worse: own-tools and own-agent, equal weight, ratio above 1.05 with the lower end above 1 = fail.
- Below 0 but under 0.4 %: positive, too small to separate from the noise of a scale refit.
- Reported next to it: pooled KL, top-1 agreement, p99, by text type, both tool packs apart, card time against the plan. One encode: a pass says nothing about other encodes yet.

## Amendment, 12-23, before any 27B card time and before the check ran (lead's order)
**Reason:** dad1 has been off the network since ~1:28 PM CT, so the 0.8B check (`same08`) can't run. It is replaced by a check on box2 with the 2B (`same2b`). Documents, arms, stop rules and verdict above stay; the 90 card-min count for the 27B steps only.

**The check:** Qwen3.5-2B, w464's K 2.5 root; 100 documents of the stopped 2B loop's slice L (first 1,024 tokens, corrected mask), 24 for directions, 16 windows, 25 held back; no judge document of any slice. AUTO's coarse round, seed 0, three times:
1. `old`: the whole-model code as committed for the 0.8B's runs (`2045ca2`);
2. `new`: the layer-by-layer path with the same settings;
3. `set27`: the new path with the 27B's settings (batches of 4,096, smaller head blocks, typical document). It must finish; its strengths are not compared, because the head blocks change the sampled curvature.

**`old` and `new` agree when** the same ridge factor and step are chosen, every held-back KL is within 2e-5 relative, every slope within 0.1 % of the largest one, the written scales differ by at most 1 % of the edit (RMS) and none by more than 0.2 % (about two f16 steps), and the norm gains by at most one bf16 step (2^-7).
**Memory:** what lies on the card is counted for the 2B and the 27B at the tightest points of a layer; if the 2B measures more than counted, the 27B's solve is scaled up by that factor. Limit 30.0 GiB for the direction pass and for the measuring. A broken limit stops the group before the 27B.

**Changed in the tool with it (memory only, no result changes):** the taps of a layer are joined one linear at a time, and 16 instead of 9 GiB stay free for the solves on the 27B. My count for the plan was too low: a layer's taps are 7.4 GiB for each of the two models, so the first version could have reached about 32 GiB.

## Amendment 2, 12-23, after `same2b`'s first result and before any 27B card time
**What failed:** old and new code differ in the held-back KL by up to 0.156 % (limit 2e-5). Everything else passed: same choice, slopes identical, 5 of 976,896 written scales and 2 of 100,352 norm gains differ by one storage step, memory 25.7 / 28.9 GiB. The unedited KL is bit-identical in both, so the whole difference sits in the edited reads. All four edited settings read lower with the new code (-0.04 to -0.16 %).
**Suspected cause:** the solve's sums run in another order (host instead of card), so the strengths differ in about the 7th digit. The live f32 scales then differ in their last bits, and bf16 rounding inside the model falls differently.
**Test that decides (`noise2b.py`), written before it runs:** (a) the same strengths in the whole and the layer-by-layer model read the same KL within 2e-5 in every setting; (b) 16 redraws of the strengths' 7th digit show the KL's own scatter, and the old / new difference is at most 3 sqrt(2) of its standard deviations. If either fails, the group stops before the 27B.
**This replaces the 2e-5 limit on the KL between old and new, after seeing that result.** The other limits stay.
