# #360 · w369 — IQ8R-style int8 as the top trunk menu level (Part A: encoder + tensor-level proxy; Part B: serving design)

Question (user 12-13): give every trunk tensor an int8 option at the top of the menu. Trellis codes output int8 values but top out near K_eff 6.6–6.7
(#285); a real int8 tensor uses all 8 bits. Full report: `rad-local/workers/out/w369.md`; numbers `data/w369/`.

## Code
| file | what |
|---|---|
| `run369.py` | `rxq quant` on the CPU (`RXQ_CPU_STANDIN=1`): the production path (calib H_in, H_out-blocks two-sided LDLQ, #117 order, refit, su / sv + Hadamard 128) with w361's exact Viterbi (trellis arms) or plain integer rounding (`I8_MODE` tensor / tmse / ob128 / col / g128, `I8_BITS` 6–8): LDLQ + rounding = GPTQ |
| `mkjobs369.py`, `lane369.sh` | job list ("arm key", the 19 w361 tensors) and a restartable lane (first mkdir of a job's lock runs it; done = its rowerr file) |
| `analyze369.py` | per-tensor H_in- / H_out-diag-weighted decoded-weight error (rowerr files), ratios to every trellis level, trellis-equivalent rate K_eq per int arm, geomean + 90 % tensor bootstrap |
| `stock369.py` | the stock radiance int8 form (IQ8R: input fwht128 only, bf16 scale a (row, 128 of K), GPTQ vs H_in / RTN) on the same tensors, written as rowerr arms `sgptq` / `srtn` |
| `radmap369.py` | {weight: K} of a released .rad from its headers (the shipped 6.00 / 7.00 maps in `data/w369/`) |

Arms: `tK` = mad trellis at K (6, 6.5, 7, 7.5, 8); `i8` = int8, one global step (the quantizer's g_scale search; per-row = svh); `i8tmse` = one global
step, MSE-best clip over the whole weight; `i8ob128` = a step per 128-column block of the rotated output (commutes with the output Hadamard → folds into
svh: same format as `i8`); `i8col` = f32 step per rotated output column (+32 / k bit); `i8g128` = a step per (row, 128 of K) (+0.125 bit, IQ8R's layout);
`i7*` / `i6*` = the same with 7- / 6-bit signed codes (q ≤ 63 / 31; only the G128 forms were run to the end). C9 and tile CD off in every arm (both read trellis codes); error is pre-C9.

## Rerun (colo)
`source /data/work/w361/env361.sh` (w361's rxq / exllamav3-frac snapshot, H_out bn1920, `libvchain.so`); `python3 mkjobs369.py /data/work/w361/map214.json jobs.txt [ARMS]`;
`bash lane369.sh jobs.txt r1 8` × 4 lanes; `python3 stock369.py r1 <keys>` (HESS / MODEL from env361); `python3 analyze369.py r1 $HOUT out.json`.
Result (12-13): `data/w369/analysis.{txt,json}`; summary in the report. Outputs `/data/work/w369/r1/<arm>/` (t-*.safetensors codes, wq/*.rowerr.npz, log.jsonl).
