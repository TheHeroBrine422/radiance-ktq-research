# 474: decode cost of a long window, chained tail-biting and pkb (w487, INDEX #474)
Kernels: radiance-ktq branch `wip/w487-long-window` (on w484's `wip/w484-pkb`, keptn main 64d264c), as patches in `patches/`. Report: w487.

Switches (all compile-time, defaults = today's code objects byte for byte): `KTQI_LONG` 16..24, `KTQI_RING` 0 / 1 (output rows, w483's layout) / 2 (anti-diagonal of a 128 x 128 block, w361's order; GEMV and nt decode only), `KTQI_RING_N` (plugin builds), `KTQI_PKB*` (type 4 = pair form, 5 = 24-bit).

## Rerun
1. `scripts/build.sh name "flags" ...` (`scripts/all.sh` = every variant): each variant one shared library of the real kernels (`plugins/ktqi/tests/w487_variant.hip`), and the driver `w487_bench.cpp`.
2. `bench check --v name=lib.so[:ring_n] --K ...`: output bytes of every path against the same kernel reading `w487_ref.h`'s values. `W487_NEG=1`: must fail for every long / chained variant.
3. `scripts/q3.sh`: timings (`bench time`), variants interleaved launch by launch, weights cold, two rounds; `agg.py FILES` makes the tables, `isa.py DIR base v...` the instruction counts.
4. Host checks: `scripts/ref_test.cpp` (mad and pkb against ktqi_decode.c and w484's vectors), `ring_test.cpp` (chained windows against ktquant-w483's own definition; its first lines are cut out of that tree's headers), `ref2.cpp` (`ktqi_decode_tile_window`), `plugins/ktqi/tests/w487_fit.py` (longest window a rate).
5. Whole plugin: `scripts/bx.sh`, `bx2.sh` (builds with the oracle at the same window / ring), `pt.sh` (keptn's own GPU tests), `ident.sh` (default flags against keptn main), `moeb.sh` (routed MoE bench).

## The chain inside a 128-row block (12-22)
- `patches/inner-chain-on-w490-n8.patch`: `KTQI_RING 3`, on `wip/w490-n8` (c231733).
- Kernels and timing (box2): `scripts/bc.sh` builds the variants, `scripts/qe.sh CARD` runs the bit check, the negative control and two timing rounds; `agg.py tE_*.jsonl`.
- Encoder: `src/seq.cpp` (needs `../470-long-window/src` and `../355-code-search/src`; `g++ -O3 -march=native -std=c++17`; `./seq K=3 L=20 first=0 nr=4 [B=32] [D=64,128] [rho=0.02,0.07]`), read with `seqagg.py`.
- `rho2.py HOUT_DIR MODEL_DIR N`: size of the output feedback between neighbouring tiles.
- `data/box2/`: round 1 of pkb (A), windows and chains (B), layouts (C) on box2.
- `data/inner/`: two timing rounds of the inner chain (`tE_*`), bit check, negative control, instruction counts. `data/seq/`: simulation (`run1` first settings, `run2` final, `run3` with a second pass over a tile's last 32 positions), `tables.txt` = `seqagg.py` of each; job lists `scripts/seq-jobs*.txt`.
- **Outcome (12-23): not adopted.** Faster than the ring across blocks at 1 row and at K 4, but still 6 / 16 % over no ring at 1 row at K 3 / 4, and it loses part of the ring's gain.
