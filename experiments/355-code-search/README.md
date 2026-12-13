# 355-code-search — a search tool for decode codes that dominate mad (w355, INDEX #343; run2 extension w359, INDEX #347)

**w359 (12-13): run2** = V = 2 / V = 4 multi-weight codes at hand-count VALU ≤ 5.0 a weight + a small-LUT terminal (fitted
tables in LDS). Design: `DESIGN.md` §6; how to run: §6 below; report `rad-local/workers/out/w359.md` (lab-local). run1 is
unchanged and reproducible (`scripts/regress_run1.sh`).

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

## 6. run2 (w359, INDEX #347) — multi-weight codes and the LUT terminal

Files added: `run2.json` (L16, V = 2 + V = 4 + LUT), `run2-L20.json` (optional: V = 4 only at L20), `scripts/regress_run1.sh`
(run1 / w277 bit-for-bit check), `scripts/smoke_w359.sh` + `scripts/smoke_table.py` (hand-made programs vs mad / GF2),
`data/w359-*` (smoke results). New cs355 modes / arguments: `structs family=run2`, `stageA feat=2 valu_max=5`, `lutfit`.

### 6.1 Build and check (colo, ~10 min)
```
# sync this folder to colo /data/work/w359/src (scp), then
cd /data/work/w359 && g++ -O3 -march=native -std=c++17 -o cs355 src/src/cs355.cpp && ./cs355 selftest     # 0 failures
bash src/scripts/regress_run1.sh /data/work/w359        # last line "regress_run1: 0 differences" (needs /data/work/w355/run1, /data/work/w277)
```

### 6.2 The search (colo, `--par 30`; ~65–70 CPU-h, ~2.5–3 h wall)
```
mkdir -p /data/work/w359/run2 && cp /data/work/w359/cs355 /data/work/w359/run2/
cd /data/work/w359/src && python3 search355.py plan --root /data/work/w359/run2 --cfg run2.json
setsid nohup python3 search355.py run --root /data/work/w359/run2 --cfg run2.json --par 30 > ../run2.log 2>&1 < /dev/null &
python3 agg355.py --root /data/work/w359/run2 --out /data/work/w359/run2/report.md --json /data/work/w359/run2/frontier.json
```
Phases (restartable as run1; AM / CALM / FITM are no-ops, PRIOR copies run1's best V = 2 masks):

| phase | what | CPU-h (colo under load 12-13: ~4.3 ms a V ≤ 2 L16 tile encode, ~5 ms V = 4 L16, ~45 ms a feat=2 stage-A program) |
|---|---|---|
| REF | mad / i8c / GF2 on B0 / B1 tiles | < 0.3 |
| A | 908 structures: V = 2 one-word 538 × 2,000, two-word 44 × 3,000, V = 4 313 × 1,500, LUT 26 × 600 = 1.67 M programs | ~21 |
| CAL / FIT | 12 random programs a non-LUT structure → B0 (K2 / K4, 64 tiles, 3 scales); ridge predictor (feat2 features) | ~5 |
| B0 / B0V | 15,000 by prediction (10 % control) + ≤ 300 a VALU class + ≤ 10 a structure | ~12 |
| LS | 3 generations × 200 elites × 10 mutants | ~3 |
| LF | 24 index maps a V (25 % random control) × rates with V·K ≤ min(16, L, lb) → 168 Lloyd fits (8 rounds × 2,048 tiles) + B1 at each fit's rate | ~3 |
| B1 / B1E | ~1,100 programs (top 300, best a structure / VALU class, run1's carried frontier codes) × rates × 512 tiles × 5 scales; 3 edge rounds | ~22 |
| B2 | finalists + refs + carried run1 codes × rates × 4,096 seed-777 tiles, per-tile D | ~2.5 |
| LX | top 8 programs at L20 exact / L24 (V ≤ 2, k ≤ 6: beam; else exact on 64 tiles) | ~2 |

Report (agg355.py): as run1 plus "Best B1 dK a family" (V2 W1 / W2 / LUT, V4 W2–W4 / LUT, with VALU and LDS reads a weight).
Copy back `report.md`, `frontier.json`, `predictor.json`, `lists/`, `LUT/` (tables, ≤ 4 KiB each) and the B2 / LX jsonl into
`data/w359-run2/`. Merge with run1: run1's frontier codes are carried (`carry`) into run2's B1 / B2, so every run2 finalist is paired
with them and mad / GF2 on the same seed-777 tiles; nothing needs joining across roots.

### 6.3 Optional: V = 4 at L20 (`run2-L20.json`, separate root)
V = 4 at L16 has memories of 8 / 4 / 0 bits at K2 / 3 / 4 (DESIGN §6.1) and loses ≥ 0.09 bit; L20 is the cheapest window that gives
V = 4 a real trellis, but L > 16 needs the format's L field and kernel support (#270). Reduced counts (~70 CPU-h: V = 4 encodes are
16× dearer at L20); run only if the L16 run leaves V = 4 interesting and the L field is on the table.

### 6.4 GPU (dad1 / box2, one card)
```
python3 gpu/codegen355.py run2/lists/B2.txt gpu/codes_gen.h && bash gpu/build.sh run2/lists/B2.txt   # LUT specs: F= paths readable here
HIP_VISIBLE_DEVICES=0 LOCK=/root/card0.lock bash gpu/run_bench.sh times.jsonl reps=50 Ks=2,2.5,3,3.5,4   # dad1
python3 agg355.py --root RUN --times times.jsonl
```
V = 4 and pair codes run K ≤ 4. The LUT is uploaded once and copied into LDS by every workgroup (GEMV: 256 threads; prefill: next to
its 2 × 5 KiB activation / weight tiles); every code / rate is checked against the CPU reference (all 65,536 states' values, GEMV 1 /
8 rows, prefill tile) before timing.

### 6.5 Smoke results (12-13; NOT search results)
See `data/w359-smoke/` and the report. Headline (seed 555 tiles 3,000..3,255, 7-point scale grid, dK vs mad L16):
V = 2 LUT (2^11 × 2, Lloyd) −0.001 / −0.025 / −0.080 at K2 / 3 / 4; V = 2 two-word (madt) −0.023 / −0.032 / −0.070; run1 pair
−0.028 / −0.075 / −0.148; V = 4 L16 ≤ −0.087 at K2; V = 4 L20 ≤ −0.037 at K2, ≤ −0.108 at K3; GF2 +0.017 / +0.027 / +0.031.
Paired (2,048 fresh seed-555 tiles from 5,000, `scripts/smoke_paired.sh`, `data/w359-smoke/paired/table.md`): V = 2 LUT K2 −0.0018
[−0.0027, −0.0009].
