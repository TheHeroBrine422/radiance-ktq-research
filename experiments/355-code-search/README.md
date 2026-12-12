# 355-code-search — a search tool for decode codes that dominate mad (w355, INDEX #343)

Design and the searched space: `DESIGN.md`. Report: `rad-local/workers/out/w355.md` (lab-local). Everything here is CPU
(colo) except `gpu/` (one gfx1201 card). Nothing has been run at scale yet: the lead runs the commands below.

| file | what |
|---|---|
| `src/prog355.h` | the decode program (op sequence → value), shared by the CPU tools and the GPU bench; VALU model |
| `src/spec355.h` | text specs, value tables (programs or `ref=tab:` table files), rate patterns, scale centres |
| `src/space355.h` | structures (op-kind sequences ≤ cap extra VALU), discrete grids (mixed radix), samplers, mutation |
| `src/trellis355.h` | the stage-B encoder: w277's `bt.cpp` (#270) with int16 tables, AVX2, k ≤ 8, no OpenMP |
| `src/cs355.cpp` | the binary: `selftest`, `structs`, `stageA`, `mutate`, `keff`, `dump` (usage in its header) |
| `search355.py` | the driver: phases AM → REF → CALM → FITM → PRIOR → A → CAL → FIT → B0 → LS → B1 → B1E → B2 → LX |
| `agg355.py` | report: coverage, predictor, screens, B2 finals (paired CIs), frontier, dominance, 1–3-code sets, L table |
| `realcheck/rc355.py` | proxy error on 20 rotated 27B tensors vs mad (w278's step-2 harness, held-out H) |
| `gpu/bench355.hip`, `gpu/codegen355.py`, `gpu/build.sh`, `gpu/run_bench.sh` | gfx1201 microbench (c1 / c8 / prefill / moe) with CPU-reference checks |
| `data/gpu-smoke*-dad1.jsonl` | smoke timings (dad1 RX 9070 XT, 6 codes, K2 / 2.5 / 4) |
| `data/repro-w277.txt` | mad / i8c / GF2 reproducing w277's per-tile D (colo) |

## 1. Build and check (colo, minutes)

```
# copy this folder to colo (scp: the ssh helpers' stdin is unreliable for tar pipes), then:
cd /data/work/w355 && g++ -O3 -march=native -std=c++17 -o cs355 src/src/cs355.cpp && ./cs355 selftest     # 0 failures
bash src/scripts/repro_w277.sh            # mad / i8c / gf2 vs w277's per-tile D: every line "max|dD| ... = 0"
```
`selftest`: bt's brute-force trellis checks, mad == the ktqi oracle formula (L16 and L24), spec round trips, rate patterns,
the antipode property, 7,200 random programs in range, AVX vs scalar bit-identical.

## 2. The search (colo, single-threaded jobs; ~40–60 CPU-h, ~2–3 h wall at --par 30)

```
mkdir -p /data/work/w355/run1 && cp /data/work/w355/cs355 /data/work/w355/run1/
cd /data/work/w355/src && setsid nohup python3 search355.py run --root /data/work/w355/run1 --par 30 > ../run1.log 2>&1 < /dev/null &
python3 search355.py plan --root /data/work/w355/run1        # counts only
```
Restartable (kill and rerun the same command: finished jobs are skipped; seeds come from job names). `--until PHASE` stops
after a phase; `--only PHASE` runs one; `--cfg FILE.json` overrides `CFG` (search355.py); `--min-mem-gb` (30) holds new jobs.
References: `cfg["refs"]` (mad as a program; i8c / GF2 from w277's tables in `/data/work/w277/cb`).

| phase | jobs | what | CPU-h (colo, ~10 ms a stage-A program, ~4 ms a tile-encode at L16) |
|---|---|---|---|
| AM | 67 | exhaustive mask sweep: 594,326 (V = 1) + 734,449 (V = 2) programs | ~2.5 |
| REF | ~20 | mad / i8c / GF2 on the B0 / B1 tiles | < 0.2 |
| CALM, FITM, PRIOR | 75 | 1,500 AM rows → B0, predictor, 256 best masks a V | ~0.6 |
| A | ~720 | 358 structures × 3,000 programs (masks from the prior with p 0.7) = 1.07 M | ~2 |
| CAL, FIT | ~720 | 20 random programs a structure → B0, refit | ~3 |
| B0 | ~2,000 | 20,000 programs by predicted ΔK (10 % random control), K2 / K4, 64 tiles, 3 scales | ~8 |
| LS | 3 gens | 200 elites × 10 one-move mutants a generation → B0 | ~2.5 |
| B1 (+B1E) | ~2,000 | ~660 programs (top 300 + best a structure + best 3 a VALU class) × 6 rates × 512 tiles × 5 scales | ~11 (+2) |
| B2 | ~1,500 | ~60–80 finalists + refs × 6 rates × 4,096 seed-777 tiles, per-tile D | ~2–3 |
| LX | ~200 | top 8 + mad / i8c at L20 exact (512 tiles) and L24 beam 2^16 (128 tiles), K2 / 2.5 / 3 / 4 | ~6 |

Stage A total ≈ 2.4 M programs. Disk: < 2 GB (TSVs ~0.6 GB, per-tile D small). RAM: < 100 MB a job at L16, ~1 GB at L24 beam.

```
python3 agg355.py --root /data/work/w355/run1 --out /data/work/w355/run1/report.md --json /data/work/w355/run1/frontier.json
```
gives: stage-A coverage per structure (distinct grid points / grid size), the predictor's test-half R² / Spearman / top-5 %
recall, the B0 best per structure and the control-share miss rate, B1 per rate (best overall / at VALU ≤ 4.25 / ≤ 5.25,
refs), **B2 finals with paired ΔK_eff vs mad and 90 % tile-bootstrap CIs**, the per-rate frontier and dominance verdicts
(VALU model until GPU times are given), the best 1 / 2 / 3-code sets, and the L20 / L24 table (ΔK vs mad L16 and vs mad
at the same L, encode evaluations). Copy `report.md`, `frontier.json`, `predictor.json`, `lists/` and the B2 / LX jsonl back
into `data/run1/` (not the TSVs).

## 3. Real tensors (colo, after B2; ~110 s an arm (gate_up smoke: scale search 32 s + LDLQ 76 s): 10 codes + mad × 20 tensors × 3 rates ≈ 20 CPU-h, ~1 h at 24 jobs)

```
source /data/work/w278/env.sh; export S2_TB=1            # w278's tree: harness, Hessians, held-out halves
cd /data/work/w355 && head -12 run1/lists/B2.txt > rc_specs.txt      # or the frontier codes
python3 src/realcheck/rc355.py tables rc_specs.txt ./cs355 /data/work/w355/rc1
python3 src/realcheck/rc355.py jobs /data/work/w355/rc1 rc_jobs.txt 2,3,4      # 20 tensors x K (integer K: tail-biting)
setsid nohup python3 src/realcheck/rc355.py run rc_jobs.txt x 24 > rc1.log 2>&1 < /dev/null &
python3 src/realcheck/rc355.py report /data/work/w355/rc1
```
One job = one (tensor, K), all codes (mad = c0) through the same scale search and LDLQ; output ΔK_real = −log4 of the
held-out error ratio vs mad, mean over tensors with a tensor-bootstrap CI and per family. V = 1 codes only.

## 4. GPU (one card, ~1–2 min build a code on the CPU, ~10–20 s a code on the card)

```
# on box2 (or dad1): the finalists (mad is added as code 0), then build and run on one locked card
python3 gpu/codegen355.py run1/lists/B2.txt gpu/codes_gen.h && bash gpu/build.sh run1/lists/B2.txt
HIP_VISIBLE_DEVICES=N LOCK=/data/q27/locks/cardN.lock bash gpu/run_bench.sh times.jsonl reps=50     # box2 (w323's scheduler / lock)
python3 agg355.py --root RUN --times times.jsonl                                                       # dominance verdicts
```
The binary refuses any device that is not gfx1201 (never the iGPU) and checks every code / rate against the CPU reference
before timing it (exit 1 on any mismatch). Rates 2, 2.5, 3, 3.5, 4, 5 (pair codes ≤ 4); shapes: 27B gate_up / down / qkv
(c1, c8), the same two at M = 512 (prefill), 8 experts of 1536 × 2048 and 2048 × 768 (moe). Times are median µs a launch.
A code that wins here is confirmed in keptn's kernels (DESIGN.md §4: the `ktqi_mad_hash` drop-in) before any adoption.

## 5. Dominance rule (pre-registered)

Per K: a code dominates mad if (a) ΔK_eff ≥ 0 (B2 lower CI bound) and every measured time ≤ mad, or (b) ΔK_eff > +0.01
(lower bound) at ≤ 1.02× mad's time on every bench and shape, or (c) every time ≤ 0.9× mad at ΔK_eff ≥ −0.002 (point).
Real-tensor ΔK (§3) must agree in sign before a code goes to a KL read; L > 16 needs the format's L field (#270).

## Smoke results (12-12)
- `cs355 selftest`: 0 failures (VM AVX2, colo AVX-512).
- mad / i8c / GF2 reproduce w277's per-tile D exactly (colo, 128 tiles, K2 / 2.5 / 3 / 4): `data/repro-w277.txt`.
- Driver end to end on a toy config (VM, every phase, rerun = no-op) and a cap-2 probe on colo (30 structures, 360 random
  calibration programs at B0): predictor test-half Spearman 0.93 / 0.96 at K2 / K4 (`data/probe-cap2-predictor.json`).
- i.i.d. smoke of five hand-made programs + i8c (`data/iid-smoke.txt`, selection tiles, NOT a search result).
- Real-tensor harness on one tensor (`data/realcheck-smoke-10-ffn_gate_up-K2.jsonl`).
- GPU (dad1, 6 codes × K2 / 2.5 / 4, all checks exact): `data/gpu-smoke*-dad1.jsonl`.
