# Step A on the 27B, and the 2B loop started from D1 (w498, #468): rules, 12-23 ~12:55 PM CT, before any of these reads

**Statistic (user rule).** Every KL comparison is decided by the **typical document**: HL of the per-document log ratios with its 95 % document interval (`tools/eval/typical.py`, research main), several draws averaged per document first. The pooled ratio and the tail guard (excess mass above 1.5x; > 0.5 % fires) stand beside it. **The prices inside a pass are KL sums over the documents,** as in the first loop; nothing is judged on them.
**Mask:** tokens the model writes itself (#491), except the 27B's uniform pass: old mask, because w480's reads there used it (text and chat; nearly the same).

## A. 27B go / no-go (limit 1.0 card-h, `dial27.py`, `ana27.py`)
Two pricing passes on #466's store codes (mad, no psp): at **uniform K 2.5** on w480's 65 probe texts of round 1, and at **DW** on the 52 probe texts of w480's second round. One sum per matrix and document; exact KL, bf16 head.
**Known:** w480's 29 half-bit mixes around uniform (read before; I have used them on old layer sums: rank correlation 0.79 typical, 0.81 pooled; weights alone 0.01 / 0.07); DW, S and uniform on w480's slices; half the sum / KL at another uniform encode 0.97 typical, 0.94 pooled. **Unknown:** both passes; w480's 29 quarter-bit mixes around DW (not run yet).
0. *Code check, before the 27B:* the same program on the 2B gives the stored numbers of `dial2c.py` (KL within 0.5 %, matrix sums within 3 % relative RMS). Else stop.
1. **Sum rule:** half the sum over all matrices / real KL of the typical document within **0.8-1.2 at both points**.
2. **Ranking at uniform:** the loop's price (half a matrix's own damage, half its family x depth quarter's; measured rate curve) against the 29 mixes' typical-document KL: rank correlation **>= 0.85** and above the old layer sums' 0.79. A matrix alone, one sum a layer and weights alone are shown beside it.
3. **At DW, reported, no mark:** the same against the 29 small mixes when they are read (predicted spread 0.013, about one read's error). A clear negative (upper end below 0) stops us all the same.
**GO = 1 and 2.** 1 without 2: no loop on the 27B, DW stays. 1 missed: the 27B's prices are not used at all.

## B. 2B loop from D1 (limit 1.3 card-h, `step498.py`, `judge498.py`)
**Question:** does the loop improve a DW-type map (30 mixed KL reads, measured rate curve)? D1 is that map on the 2B, exploratory, read once on J.
- **Levels:** w480's 2 / 2.5 / 3 / 3.5 / 4 plus w460's 2.25 and 2.75 with today's swj added (`quarter498.py`, which must first reproduce w480's K 3 exactly). Quarter steps up to K 3; above it only half steps exist.
- **Loop:** as the first one (`PREREG-LOOP.md`), at most 3 rounds, at most 25 % of the weights a round, exact bytes, moves only where clear of the document noise. Score 60 % text, 15 % own-tools, 25 % own-agent (= 30 % tools + 10 % agentic; the agent turns carry both), each in units of its KL at D1.
- **Documents:** 148 texts (the first loop's), 92 tool turns and 25 agent turns our own 27B wrote. The reference is the 2B's bf16 model on that text, so the reference is valid, but the 2B did not write these turns. Near-copies of the judge are out (6).
- **Stops, on the loop's own documents, typical document:** the score of the three sources does not fall; own-tools or own-agent more than 10 % above D1 (one encode: a redraw moves these turns by about 2-4 %); no clear move; 3 rounds.
- **Judge, once: JT, fresh** (`select498.py`, `sets498.py`; ledger lines first): 400 new texts, `own-tools-judge1` (49, read once by w506 on the 27B), `own-agent-judge2` up to 8,192 tokens (27). Maps: D1 and the loop's end map, **two draws of the codes each** (b = every tensor encoded with seed 1). Uniform, two draws, only if the card budget allows; reported.
- **Verdict, text decides:** *the loop adds to D1* = typical-document interval below 0 on the mean of both draws, and both draws below 0. *Worse* = interval above 0. Else *no gain shown*, with the interval as the bound on what could be hidden.
  own-tools and own-agent apart: *worse* = typical document > +5 % with the lower end above 0. Tail guard reported for every cell.
- If the loop ends at D1 itself (no step helps), only D1's two draws and uniform are read.
- glaive, hermes and when2call are not read: their packs stay fresh.

## What the two together mean for step B on the 27B (my recommendation will follow this)
GO in A and a gain in B: recommend the 27B loop from DW. GO and no gain: recommend against it, unless the interval in B leaves room for 2 % or more. NO GO: against it.

## Note, 12-24 (after the reads)
- **Changed after a result (lead, 12-23 6:24 PM CT):** `quarter498.py`'s swj check. First version: bit equality (2 of 6 tensors). Second: largest difference 0.2 % and at most 5 % of the values above 0.1 %, failed on layer 2 (largest 1.26 %, 0.1-0.2 % of the values). Third, set after seeing that: largest 2 % and at most 0.5 % of the values above 0.1 %.
  The passing run then showed the same size between two runs of its own (layer 1: 0.3 % of the values, largest 1.2 %), so it is the card's non-determinism, not a setting. This touches only the levels K 2.25 / 2.75, no KL rule.
- Uniform was not read on JT (card budget: 1.20 of 1.3 card-h used).
