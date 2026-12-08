# Profiling protocol (user 12-08: replaces the w310 full factorial)

w310's full factorial (every model × TP × c × ctx × bpw × options × thinking, profiler on and off) took ~30 h and was stale a day later
(#167, 2.7.0). From now on profiling is **per arch, focused, and repeatable**, and each arch is optimized on its own.

## Packets
**P1: TP1 packet, per arch** (one card, ~1.5–2 h; the 4 cards run 4 arches in parallel — the TP1 noise gate accepted 4 parallel lanes).
- Middle bpw only; c1 / c4 / c8 × 4k and 32k; drafter ON (the user-facing number) and OFF at c1 / c8 (step time without acceptance noise);
  prefill 8k / 32k.
- One rocprofv3 `--kernel-trace` run (radiance ≥ 2.7.0 supports it under AQL) on c1 / c8 decode + 8k prefill → per-kernel time shares.
- Live VRAM and host RAM per cell (from the server's own accounting).

**P2: TP2 / TP4 packet, per arch** (only arches where TP matters: 27B, qwen4, gemma4-31B, ripple; ~1 h each, serial, nothing else on the box).
- c1 / c8 × 4k, drafter ON and OFF at c8; the all-reduce / sync share from the kernel trace.

**Anchor set** (~20 min an arch, TP1): c1 / c8 decode drafter on + 8k prefill. Run on **every** arch after any change to a shared kernel (ktqi,
libr4d paths) as a cross-arch regression check.

Not by default (only when a question needs it): bpw ladders, option sweeps, thinking-level grids, 128k contexts, tier-2 models.

## Use
- Optimize one arch at a time: P1 (and P2 if relevant) → plan → change → **interleaved A/B** (w318 harness: same card, ≥ 6 pairs, drafter off
  for step time + one drafter-on read) → anchor set on all arches if a shared kernel changed.
- Re-run an arch's packet when its hot path changes upstream (a keptn / rkcth PR) or on a new radiance release; packets are dated and tagged
  with the radiance + ktq commits.
- Profiler overhead: report the trace run's slowdown; never mix traced and untraced numbers.
