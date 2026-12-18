# 381 — psp=fast outside K 2 to < 5 (w392)

ktquant `wip/w392-psp-fast-ka1` (on `hero/w382-psp` 97f4277): the corridor search of psp (#379) now also runs at KA 1 (K 1 to
< 2). A tuned kernel, `cpspd_kernel_a1`, holds the costs of 32,768 nodes in the 64 KB of LDS. Inside a backward step, the level
histograms (one per wave) and the cut live in the dead cost array. The reference and survivor kernels were extended to 32,768
nodes. From K 5 on, `psp=fast` runs exact psp (user decision 12-17).

## Result (low-K bench, R9700, box2 card 3; `data/w392/tables-lowK-box2.md`)
L3k / L39o / L20out at K 1.25 / 1.5 / 1.75, two-sided production args, ktquant's own signs. Quantize time is from the tool,
warm, except exact psp.

| arm | H_in proxy / exact psp (pooled 9, 90 % tensor-bootstrap CI) | gain kept | quantize / plain | exact psp / plain |
|---|---|---|---|---|
| 512 members, 2 rounds (default) | 0.9994 [0.9990, 0.9999] | 102–104 % | x5.77 (x4.2–7.0) | x84.6 |
| 256 members, 2 rounds | 0.9997 [0.9993, 1.0002] | 101–103 % | x5.40 | |
| 512 members, 1 round | 1.0076 [1.0062, 1.0089] | ~78 % | x3.49 | |

- Default kept at 512 members / 2 rounds, the same as KA 2..4. 256 members is the same quality within noise at 6 % less time;
  that is not worth a per-KA rule. 1 round loses about 22 % of the gain.
- Only 3 tensors (exact psp is x85 at these rates, about 5 card-min a tensor per K). The data are proxy-level; there is no KL
  read.

## K >= 5 (not adopted; g1 / g3 probes, `data/w392/runs`)
- With 512 members the corridor cost x5.9–13 of plain on L3k and x7.6 (K 5) to x18 (K 7) on L39o. Exact psp is x8.5 at K 6 on
  L3k.
- The survivor work grows as members² · 2^D / nodes. The KA 5..7 kernels were written: bit-exact (selftest), 0 spills.
- They were dropped from the branch per the user decision (12-17).

## Rerun
- dad1: `run392.sh BUILD selftest bc` and `run392b.sh`.
- box2: `box2392.sh BUILD st|loA|loB|loC|fin`, one w323 queue line per stage.
- Tables: `ana392.py DATA LABEL`.
