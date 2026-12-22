# gpubench: can a card run the code search? (#477, lead, 12-22)
One R9700 against one free thread of box2's EPYC 7443, on the search's own CPU code (`core.h`, `trellis355.h` from `exp/w490`) with the same inputs. `build.sh`, then `gpubench` (one pass), `gpubench b` (batch sizes), `gpubench c` (CPU only). Raw output: `results/`.

| Part | card | CPU threads it replaces | check |
|---|---|---|---|
| quick score (`Eval1`, three rates, two-step programs through one interpreter kernel) | 2.9 M programs/s | 132 | 7,180 scores, max difference 2.5e-5 |
| exact search L16, K 2 / K 4 | 13,600 / 21,000 tiles/s | 75 / 178 | identical costs |
| exact search L20, K 2 / K 3 | 800 / 1,070 tiles/s | 73 / 104 | identical costs |

- Best batch: 256 tiles at L16, 16 at L20 (the two cost arrays then fit the card's cache; bigger batches lose up to 40 %).
- The CPU thread ran on a lightly loaded machine; threads that share a core are slower, so a card replaces more of those.
- Not covered: 101 of the 121 instructions (more switch cases), the three-step score used by the constant climbs, rings of several tiles, fractional rates.
