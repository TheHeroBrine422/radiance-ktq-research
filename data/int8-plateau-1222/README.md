Why int8 (IQ8R) beats the trellis above K 7 (lead, 12-22). `python3 sim.py` (~1 min, 1 core): i.i.d. Gaussian weights, 10 tiles of 256 per rate, free start state (no tail-biting), scale picked per rate.

| | effective bits |
|---|---|
| mad L16 at K 5 / 6 / 7 / 8 | 4.87 / 5.88 / 6.72 / 6.79 |
| same trellis, ideal real-valued codebook, K 5 / 6 / 7 / 8 | 4.93 / 5.89 / 6.87 / 7.88 |
| mad's integer grid, every value reachable | 6.68 |
| int8, one scale for everything | 6.74 |
| int8, one scale per 128 weights (IQ8R's layout, 8.125 bpw) | 7.27 |

mad's values are integers within -122 .. 121 with a standard deviation of 37 steps, so rounding to that grid plus clipping at ~3.3 sigma limits it to ~6.7-6.8 bits at any K. The trellis itself still works at K 8 (loss 0.12 bit with ideal values). Small sample: differences below ~0.05 bit are noise.
