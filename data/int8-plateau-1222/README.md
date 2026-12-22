Why int8 (IQ8R) beats the trellis above K 7 (lead, 12-22). `python3 sim.py` (~1 min, 1 core): i.i.d. Gaussian weights, 10 tiles of 256 per rate, free start state (no tail-biting), scale picked per rate.

| | effective bits |
|---|---|
| mad L16 at K 5 / 6 / 7 / 8 | 4.87 / 5.88 / 6.72 / 6.79 |
| same trellis, ideal real-valued codebook, K 5 / 6 / 7 / 8 | 4.93 / 5.89 / 6.87 / 7.88 |
| mad's integer grid, every value reachable | 6.68 |
| int8, one scale for everything | 6.74 |
| int8, one scale per 128 weights (IQ8R's layout, 8.125 bpw) | 7.27 |

mad's values are integers within -122 .. 121 with a standard deviation of 37 steps, so rounding to that grid plus clipping at ~3.3 sigma limits it to ~6.7-6.8 bits at any K. The trellis itself still works at K 8 (loss 0.12 bit with ideal values). Small sample: differences below ~0.05 bit are noise.

## K 5-8 trellis with one scale per (row, 128 inputs) (`python3 k7scale.py 32 30`, ~1 min on 30 cores)

16 x 16 tiles, mad L16, i.i.d. Gaussian; the row scale is s0 (max / 2.75 sigma)^gamma, settings picked on half of the blocks and read on the other half (16 blocks). The scales cost 0.125 bpw.

| K | one scale, eff. bits | block scales, eff. bits | error ratio [90 % CI] | bits gained |
|---|---|---|---|---|
| 5 | 4.910 | 4.929 | 0.975 [0.969, 0.981] | +0.018 |
| 6 | 5.886 | 5.915 | 0.961 [0.953, 0.970] | +0.029 |
| 6.5 | 6.368 | 6.396 | 0.961 [0.953, 0.971] | +0.028 |
| 7 | 6.700 | 6.801 | 0.870 [0.857, 0.884] | +0.101 |
| 7.5 | 6.732 | 6.988 | 0.701 [0.691, 0.712] | +0.256 |
| 8 | 6.733 | 7.037 | 0.656 [0.641, 0.670] | +0.304 |

int8 (round to nearest): a scale per 256 / 128 / 64 / 32 inputs (8.0625 / 8.125 / 8.25 / 8.5 bpw) 7.171 / 7.275 / 7.398 / 7.548 eff. bits; per (row, 128 inputs) x per (128 outputs, input) (8.25 bpw) 7.313.
Reading, at equal size against a mix of K 7 and int8 tensors (errors averaged, the right way to mix): 7.125 bpw 0.926x the error (+0.06 bit), 7.625 bpw 0.966x; against K 6.125 at 6.125 bpw 1.135x (worse); K 8 + block scales loses to int8 at the same size. K 5-6 agrees with the negative real-tensor tests (#95, #110).

## Finer codebook for f16 math (`python3 fine.py 30`, ~10 s on 30 cores)

Same trellis and hash constants; each of the 4 hash bytes keeps 6 (today), 7 or 8 bits before the sum. The sums no longer fit int8, so this needs bf16 / f16 activations. One scale, eff. bits (8 blocks of 2,048 weights, scale picked on 8 others; noise ~0.02):

| K | 6-bit bytes (today) | 7-bit | 8-bit |
|---|---|---|---|
| 6 | 5.883 | 5.888 | 5.885 |
| 6.5 | 6.368 | 6.376 | 6.373 |
| 7 | 6.692 | 6.853 | 6.868 |
| 7.5 | 6.744 | 7.311 | 7.332 |
| 8 | 6.747 | 7.635 | 7.789 |

IQ8R's layout reads 7.275 at 8.125 bpw: K 7.5 with 8-bit bytes matches it at 7.5 bpw, K 8 has 0.49x its error. Simulation only: no real tensors, no KL, no kernel.

Correction (same day): the 8-bit-byte variant is EXL3's existing `mul1` codebook with other constants, and the simulation agrees with the old real-tensor reads: error ratio 6-bit / 8-bit 1.28 / 2.26 / 4.24 at K 7 / 7.5 / 8 here, 1.27 / 2.33 / ~4.5 for the int8 grid against mul1 (#94, E3).

## K 5-10 with f16 math (`python3 f16range.py 32`, ~1 min on 32 cores)

Effective bits, i.i.d. Gaussian; 36 tiles read (6 for the 2^20-state column, so +-0.05 there).

| K | mad | mul1 | three 10-bit fields | ideal values, L16 | ideal values, L20 |
|---|---|---|---|---|---|
| 5 | 4.92 | 4.93 | 4.89 | 4.95 | |
| 6 | 5.88 | 5.89 | 5.86 | 5.88 | 6.03 |
| 7 | 6.70 | 6.86 | 6.84 | 6.88 | 7.01 |
| 8 | 6.74 | 7.83 | 7.80 | 7.89 | 7.97 |
| 8.5 | 6.74 | 8.31 | 8.28 | 8.38 | |
| 9 | 6.74 | 8.63 | 8.73 | 8.89 | 8.98 |
| 10 | 6.74 | 8.66 | 9.53 | 9.86 | 9.98 |

Rounding a value to bf16 alone limits it to 9.24 effective bits, to f16 12.24. mul1 has its own plateau at ~8.7 (its values are 1,021 levels).
