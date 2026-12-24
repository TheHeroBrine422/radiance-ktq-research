# Per-tensor error dial on the 2B (w481, #468): rules (12-23, 2:05 AM CT, user's go), before the pass has run

**Known before writing this:** the layer-level dial on other documents (quarters 45.9 / 15.7 / 16.9 / 21.4 %, half its sum 9 % above the real KL), all of w480's maps and judge reads (I have read its report), and that in w480 the fits with the measured rate curve (D1, D3) beat `price`'s own picks. Not known: any per-tensor value.

## Pass
- **Point:** w480's uniform K 2.5 level (`levels/K2.5`, today's swj) = `price`'s center and the judge's U-2.5. Read only.
- **Price of tensor i:** s_i = dKL / dt_i at t = 1, with W_i + t (W_q,i - W_i). Exact KL against the bf16 model on **scored rows only** (gen mask); unscored positions count only through later scored rows. One pass with hooks, no stored gradients (`dial2b.py`); before it a finite-difference check on two documents (all tensors together within 0.8-1.25, else stop).
- **Documents** (`dslice481.py`): text 148 (155k tokens), tool calls 86 (71k tokens), agentic 8 (66k tokens, first 8,192 each). No document of J, of `price`'s probe or confirm slices, or of kl464B; near-copies of J left out.
- **Three dials**, each as shares of its own sum. **Mix = 60 % text + 30 % tool calls + 10 % agentic** (the lead's shares).

## Marks for the dial (text dial; all four needed)
Reference = `price`'s KL reads as damage per unit (`price481.py`: M's 90 reads, prior = weight counts only, so none of our statistics is inside). It has 24 bands and no finer resolution. A second, independent set of 30 reads (MC) agrees with it at rank correlation **0.71 over bands**: that is about the ceiling.
| mark | pass |
|---|---|
| 1 sum rule | half the sum of all s_i within 25 % of the real KL of the same documents |
| 2 depth | layers 18-23 hold >= 18 %, and every quarter lies within 8 points of the reads' 42.3 / 16.5 / 18.9 / 22.3 % |
| 3 rank correlation, damage per weight | >= 0.6 over the 24 bands and >= 0.5 over the 126 units |
| 4 split halves (odd / even documents) | >= 0.8 over the 24 bands |
Mark 2 is mostly known already from the layer sums. Tools and agentic dials: same table, reported, no mark.

## Map
- Unit price = half its own damage per weight (not below 0), half that of its family x depth-quarter group (not below a tenth of the trunk's mean), times its weights. Fixed now, no choice after seeing prices.
- Least sum of price x r(K) over the menu 1.5 - 4 at exact bytes; r = measured rate curve (4.14 / 2.01 / 1 / 0.498 / 0.251 / 0.127).
- **M2 has exactly uniform's trunk bytes (428,605,440), so "uniform's bytes" and "M2's bytes" are one map.**
- **DM-2.5** from the mix = primary. **DT-2.5** from the text dial alone = second. No other map is read.

## Judge (only if the marks pass): w480's J, once per map, with w480's reader; U-2.5 is read again and must equal the stored read within 1e-5
- Text (304 documents), pooled ratio, 95 % paired document bootstrap, typical document beside it. Tool calls (102) and agentic (16, a hint) apart.
- **Holds** = DM-2.5 on text: interval below 1 against U **and** against C2, typical document below 1 against U; and on tool calls against U: point <= +5 % and interval not wholly above 0.
- Against M2: "as good" if the interval's upper end is <= +2 %, "better" if it is below 0, else "behind". Reported, not part of "holds".
- J has been read for 20 arms by w480; nothing here is fitted on it, but the menu, the curve and this model form were chosen knowing its results. One encode per K.
- If it holds: a written proposal for the 27B with card-hours. Nothing is run there.
