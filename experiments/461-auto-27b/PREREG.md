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
