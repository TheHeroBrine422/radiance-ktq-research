# #349 · w361 — chained tail-biting on the real 27B (reopens #102)

Question: does chaining tiles (tile i's trellis starts from tile i−1's end state, one wrap per n tiles, n ∈ {4, 16}) lower error / KL vs today's per-tile
256-step tail-biting rings at the same bits, on the shipped 2.50 pick? #102 (CPU proxy, 16 tensors, free-for-all codebook mul1) found 0.996.

## What was built (no new decisions: same K per tensor as the shipped 2.50 pick, mad codebook, calib H_in, H_out-blocks two-sided LDLQ, #117 order, refit, C9)

| file | what |
|---|---|
| `vchain.c` / `vchain.py` | AVX-512 fused tail-biting Viterbi over chains of n tiles (ring of 256 n steps), fractional-K step patterns, one byte of backpointer per (step, group); n = 1 is bit-identical to `tools/e3/viterbi3.c` (K2 / 3 / 4, 24 tiles each); exllamav3's NTRY-1 wrap (free run rolled by L / 2 → wrap group → constrained run) |
| `chaincpu.py`, `run361.py` | `python -m rxq quant` on the CPU (rxq's CPU stand-in path, `RXQ_CPU_STANDIN=1`) with the greedy stand-in encoder replaced by vchain (env `CHAIN_N`); records each tensor's chain topology (`<key>.chainprev`); a vectorised ring pack |
| `decode_chain.py` | chained decode (windows that start before a tile's own ring bit 0 read the previous tile's end bits); equals `deq.decode_hat` when prev[t] = t; checked against the quantizer's own decoded weight (rel 1.5e-7 = f16 rounding), K4.25 n = 4 |
| `check_ctl.py` | control (n = 1) vs the shipped tensor of the 2.50 level |
| `mkjobs.py`, `lane.sh`, `lane2.sh`, `analyze1.py` | stage 1 driver / analysis (per-tensor decoded-weight error from the job rowerr files) |
| `assemble_arm.py`, `qad361_wrap.py` | stage 2: arm level (shipped trunk + re-encoded tensors, C9 folded) and the read wrapper (patches `rxq.deq.decode_hat` inside qad323's Student, which decodes every level to int8 / bf16 at load) |

## Chain topology
The production LDLQ with H_out blocks (`ldlq_2hess_blocks`, schedule "group") quantizes, per step, the tiles (a, c) of one anti-diagonal a + c mod 8 = s of EVERY 128-column
group at once (tiles of one row are NOT independent there: the output feedback runs inside a group). A chain = n consecutive tiles of that batch (group-major, then column):
tiles on the same anti-diagonal of one group (n ≤ 8) or of neighbouring groups (n = 16); the last chain of a batch (matrix corners) is shorter. Statistically this is the same
object as #102's chain (a ring of 256 n steps whose neighbours are other tiles); what a kernel would need to read is a fixed neighbour per tile (`chainprev`), a format question.
Control = the same code path with n = 1.

## Deviations from the production recipe (same in every arm)
- CPU RNG: the su / sv sign draws differ from the GPU's → the control is not byte-identical to the shipped tensor (it is a same-recipe re-encode with other signs).
- Tile CD (attn_qg only, −0.4…−1.3 %) is off: it re-searches tiles and cannot run on chains.
- gate / up get no swj refit (a GPU pass over the fit pool); fp32 costs instead of the GPU search's fp16 costs.

## Result (12-13, stage 1 complete; full report `rad-local/workers/out/w361.md`)
19 tensors × n = 1 / 4 / 16 + seed-1 arms (1s1 / 4s1, 13 tensors): H_in-weighted decoded-weight error vs n = 1: n = 4 0.9977 [0.9975, 0.9978], n = 16 0.9977 [0.9975, 0.9978] (19 / 19 < 1);
second draw 4s1 / 1s1 0.9976 [0.9974, 0.9978]; noise floor 1s1 / 1 1.0001 [0.9996, 1.0005]. KL not read. Numbers: `data/w361/analysis_final.{txt,json}`; control vs shipped: `data/w361/ctl/`.
`gpu/` = decode-cost emulation (patch against radiance-ktq `afe284d`, `runb_and_cfg.sh` = build config + driver, `summ.py` = summary; log / summary in `data/w361/gpu/`).
Rerun stage 1: `lane.sh jobs1.txt <out> 9` (x2), `lane2.sh jobs2.txt <out> 9`, then `analyze1.py <out> $HOUT <out>/analysis.json` (colo, `env361.sh`).
