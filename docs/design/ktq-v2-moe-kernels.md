# KTQ-V2 MoE kernels: per-expert K (B17) — design sketch

Status: **draft sketch (w333, 12-10)**, design only: no code, no GPU run. Starting point for the later KTQ-V2 MoE kernel pass.
User decision 12-09: per-expert K is KTQ-V2 work with **its own MoE kernel set**, not a change to the current ktqi MoE kernels.
keptn's input 12-10 (via the lead): "full arbitrary K per expert fights batched MoE dispatch hard; 2–3 K buckets per layer (a hot /
high-sensitivity bucket a couple of steps up, the rest on the base K) probably gets most of the gain without blowing up dispatch
overhead." → **K buckets per layer are the primary design here; free per-expert K is only the comparison point.**

Code read: keptn main `0fcd341` (ktq-2.8.0-r0.6.5, incl. #217 `feb4c01` "4-class _mod4 ETP MoE ops"), files `common/ktqimport/include/
ktqi_moe_abi.h`, `plugins/ktqi/{moe.c, ktqi_moe.hip.h, ktqi_moe_dev.h, ktqr4d_dev.h, ktqr4d_common.hip.h, ktqi_rate.hip.h}`,
`common/ktq_arch/{rad_block_moe_q_ktq.h, ktqi_moe_bank.h}`, keptn's `docs/PERFORMANCE.md` "Routed experts"; radiance `docs/OPS.md`
(weight tables), `docs/GUIDE.md` (expert_tiered, prefetch). Numbers: w322 (dense ktqi at 70–80 % of weight-read roofline, a chained
launch ~2.5 µs), w264 crossarea §0.3 (K classes), new model runs in `experiments/333-moe-kernel-sketch/` (this doc §3).

**Words used here.** *Bucket* = a group of a layer's routed experts that share one K (one rate) for a projection. *Class* = keptn's
word for one weight table of an op (today: by expert parity, or by number mod 4 for width-sharded TP4); a bucket is served by one
or more classes. *Rate* m = K × 16 (ktqi's `dtype`).

## 0. Summary

- **Recommendation: one launch per projection with per-class rate metadata** (option B below), built on the class machinery #217
  already added (`Ktqr4dGemm.cls[4]`, kernarg-resident class records, `planes_of` picking a class per workgroup, classes of different
  width), with two changes: the class of an expert comes from **bucket ranges in sort order** (not `e & 3`), and each class carries
  **its own rate**. First version: **TP1 / expert-parallel, 2–4 buckets, buckets inside one rate band** (one `RateFrac`
  instantiation reads the class's m at run time → no extra launches, no code duplication). Start the quality work at **3 buckets**;
  the op takes up to 4 because the struct already holds 4 classes.
- **Kept gain (w264's usage model, hy4-flash, extended to 5 buckets and "top" buckets, §3):** 2 / 3 / 4 / 5 buckets keep
  **0.67 / 0.85 / 0.92 / 0.95** of the free per-expert gain at mean K 3 (0.65 / 0.82 / 0.89 / 0.93 at K 4). A small "top" bucket of
  the 8 most-used experts alone keeps only 0.16–0.17; as one of 4–5 buckets it costs a little (top 8 + 3 = 0.86–0.89 vs 0.89–0.92).
  The usage model cannot see a *sensitivity* outlier (keptn's protected-bf16 experts are such cases): whether a small top bucket
  pays must be measured with per-expert costs (B15 / NariQ), not this model.
- **The cost nobody has priced yet: per-expert K at equal file bytes makes decode read more.** Under the usage model hot experts get
  more bits, so the expert bytes a routed token reads rise **+12 / +16 / +17 / +18 % (2 / 3 / 4 / 5 buckets; free +19 %)** at mean K 3
  (+9–14 % at K 4). In this model the whole equal-file-bytes gain is bought with read bytes: at **equal read bytes** (Σ u_e K_e fixed)
  the optimum is one K for all experts (§3.2). So B17 is a **VRAM-for-decode-speed trade**, a frontier option with its numbers, and the
  allocator needs a read-bytes (speed) term. Real per-expert costs carry sensitivity that is not usage; that part is free of the read
  penalty and is what the B17 fake-quant read must isolate.
- **Launch overhead:** option A (a launch per bucket) costs 2 (B − 1) extra launches per routed layer at decode, ≈ +0.15 / 0.30 /
  0.45 / 0.60 ms a step for B = 2 / 3 / 4 / 5 on Gemma-4-26B-A4B (30 routed layers, 2.5 µs a chained launch; its b1 step is ~12 ms,
  ~780 launches) = +1.3 / 2.5 / 3.8 / 5 %, and it breaks the fused `moe_ktq_down_gather` (one gather a layer). Option B adds no launch
  and a few bytes of kernarg; its risks are VGPRs / code size if the buckets need different rate policies.
- **Shared experts** (qwen4, DS4.1-F, Gemma 4's dense arm …) are separate always-active weights: they take their own K like any dense
  tensor, at no dispatch cost, and are **not counted** in a layer's buckets.
- **_mod4 (#217): reuse the mechanism, not the op.** `_mod4`'s four classes are spent on width (ETP slices by `e mod 4`) and share one
  rate; they cannot carry different K as they are (one `dtype` an op, `R` a template parameter, class = `e & 3`). What carries over:
  the 4-class kernarg record, `planes_of`'s uniform class read, variable class widths, the table-per-class declaration. Keep the
  `_mod4` ops for KTQ-V1 containers; the V2 ops generalize the class function.

## 1. What exists (keptn main, r0.6.5)

- **Ops** `moe_ktq_gate_up` / `_up` / `_down` / `_down_gather`, `_gate_up_mod4` / `_down_mod4` (`ktqi_moe_abi.h`, iface v7). Routing
  is radiance's `moe_scatter` contract: `sorted_tok` grouped by expert, `expert_offset[n_expert + 1]`.
- **Weight tables** (`RAD_OPD_WTAB`): one table a plane a class; an entry is one expert's plane. The **core requires every entry of a
  run to agree on dtype and extents** (`docs/OPS.md`), and ktqi's layout hook checks `em == g.m` per entry: **one table, one
  rate**. Experts stay separate movement units (host pool, heat engine, prefetch) — a table is a pointer array, not base + stride.
- **Classes:** `Ktqr4dGemm.cls[4]` (68 B each: 5 plane pointers, 5 strides, rows / cols), n_class 1 / 2 (parity) / 4 (mod4); classes
  may differ in width (`var_width`, #217) but **share one rate**: `m` is a scalar of the op and the rate policy `R` is a template
  parameter chosen at launch (`ktqi_moe_launch_cb_int` switches on m / 16; `_frac` on bands of m). `planes_of` reads the class record
  from the kernarg segment at a workgroup-uniform index (`c = e & 3` or `e & 1`, slot `j = e >> 2` …) — #217 made this spill-free.
- **Forms.** Decode (rw = 16: ≤ 16 rows an expert, 64 with ≥ 128 experts): one 16-row tile a workgroup, the workgroup finds its unit
  by an LDS scan of `expert_offset`; `moe_auto_pick` takes F16 WMMA with fused rotate128 + deterministic K-split (W_moe ≤ 512),
  else dot_run (byte-sum) / int8. Prefill: a units kernel, a prep kernel (rotation, int8 act-quant), the int8 WMMA tile (2–4 tiles a
  unit; the expert's weight decoded once a unit, in registers). Grid = (column blocks, units, K-slices). **The trellis decode sits in
  registers inside the GEMM loop** in every form; a decode-once int8 plane only paid at 250+ rows an expert (keptn, PERFORMANCE.md).
- **Sorting precedent:** `moe_scatter`'s `protect` list sorts protected (bf16) experts **last**; quantised GEMMs serve the first
  `n_reg` offsets, a bf16 grouped GEMM the trailing ones. Tables are declared in sort order ("e is the expert's place in the sort").
  This is exactly the mechanism buckets need (§4.1).
- **Host pool** (`--placement expert_tiered` / `auto`): pool-only experts are **read across the link by the routed GEMMs**; the
  next-layer prefetch copies the two likeliest pool experts into a ring of six expert units on the card.

Cost facts used below: Gemma-4-26B-A4B m475 TP1 decode b1 is launch-bound, ~780 launches in a ~12 ms step, experts' gate_up + down
2.3 ms; a 2048-token prefill chunk is experts' gate_up 32 %, attention 24 %, trunk 22 %, experts' down 10 %; inside the int8 prefill
tile the weight decode is 30–33 % (gate_up) / 42–47 % (down) (keptn PERFORMANCE.md). Dense ktqi at 70–80 % of the weight-read
roofline, a chained launch ≈ 2.5 µs (w322). Fractional-K decode was ~5 % slower than integer on the dense step (K1.875 18.26 vs K2
17.37 ms, kernel-perf notes (h)); the MoE forms' frac / int gap is not measured.

## 2. What per-expert K changes

1. Rate becomes a property of the class (bucket), not of the op.
2. Expert → class is no longer `e mod n_class`: buckets are chosen by the allocator, so a map (or a sort order) is needed.
3. Per-expert record sizes differ (words a tile = m / 2) — fine for pointer tables, impossible for one stacked table.
4. Read bytes per routed token change with the routing (§3.2), and so does EP balance.
5. Movement units differ in size (host pool slab, prefetch ring slots).

## 3. Allocation-side numbers (model, not KL)

Script `experiments/333-moe-kernel-sketch/buckets.py` (w264's `kclasses.py` model: loss = Σ_e u_e 4^−K_e, equal file bytes,
buckets = contiguous groups of usage-sorted experts with cuts on multiples of 32 experts, K per bucket by water-filling; input
keptn's hy4-flash expert profile, 41 routed layers × 512 experts, top-8, 24M prefill tokens; medians over layers).
RT-D3 (redteam) says this model over-predicts the absolute gain 3–7×; the *shares* are ratios inside it and should carry better.

### 3.1 Buckets vs kept gain vs read bytes

| buckets | kept share of the free gain, K̄ 3 [2, 5] | K̄ 4 [2, 6] | expert bytes read a routed token vs one K, K̄ 3 | K̄ 4 | top − bottom bucket K (K̄ 3) |
|---|---|---|---|---|---|
| 1 (today: one K a layer) | 0 | 0 | 1.000 | 1.000 | 0 |
| 2 | 0.67 | 0.65 | 1.116 | 1.087 | 1.07 |
| **3** | **0.85** | **0.82** | 1.155 | 1.116 | 1.72 |
| 4 | 0.92 | 0.89 | 1.172 | 1.130 | 2.06 |
| 5 | 0.95 | 0.93 | 1.181 | 1.140 | 2.22 |
| 2 = top 8 + rest | 0.17 | 0.16 | 1.046 | 1.034 | 1.47 |
| 3 = top 4 + 2 | 0.72 | 0.70 | 1.137 | 1.103 | 2.27 |
| 3 = top 8 + 2 | 0.75 | 0.72 | 1.141 | 1.106 | 2.21 |
| 3 = top 16 + 2 | 0.78 | 0.75 | 1.147 | 1.110 | 2.05 |
| 4 = top 8 + 3 | 0.89 | 0.86 | 1.166 | 1.130 | 2.47 |
| 4 = top 16 + 3 | 0.90 | 0.87 | 1.171 | 1.130 | 2.34 |
| 5 = top 8 + 4 | 0.94 | 0.91 | 1.180 | 1.138 | 2.65 |
| free per-expert K (comparison) | 1 | 1 | 1.190 | 1.154 | — (7 distinct K a layer on a 0.5 grid, 9 at K̄ 4; 13–17 on 0.25) |

Readings: the gain comes mostly from **the cold tail going down**, not from a few hot experts going up — a usage-defined top bucket
of 4–16 experts alone keeps 16–17 %, and fixing the first cut at 8 / 16 costs 2–10 points against free cuts. keptn's "hot bucket a
couple of steps up, the rest on the base" is the 2-bucket row (top − bottom ≈ 1.1 bit, 65–67 % kept). Extra buckets past 3 add
5–10 points each time while read bytes keep rising. A small top bucket can still pay if per-token **sensitivity** (not usage) has a
few outliers — the case keptn's protected-bf16 experts show exists ("the few whose output dwarfs the rest"); only per-expert gradient
costs on the real model can tell (§7, M0).

### 3.2 Why read bytes rise, and what that means

Usage model, equal file bytes Σ K_e = B: the optimum is K_e = ½ log2 u_e + c (4× usage ≈ +1 bit), so the experts a token is routed to
are the heavier ones and Σ u_e K_e > K̄ (table: +9 to +19 %). Equal **read** bytes Σ u_e K_e = B instead: ∂/∂K_e of Σ u_e 4^−K_e +
λ Σ u_e K_e gives 4^−K_e = λ / ln 4 for every e, i.e. **one K for all experts** — the usage model's entire gain is a trade of decode
bandwidth for file bytes. With a per-token sensitivity s_e (loss ∝ u_e s_e 4^−K_e) the equal-read optimum is K_e = ½ log2 s_e + c:
only the sensitivity spread survives a speed-neutral budget.

Consequences: (1) B17 reports **KL at equal file bytes and at equal read bytes**, plus measured decode; (2) the allocator gets a
read-bytes term (the knapsack's speed column; the usage profile gives Σ u_e K_e per layer for free); (3) at c ≥ 4 a step touches
most hot experts and many cold ones, so the step's bytes read move between the per-token figure and the file-bytes figure — measure
at c1 / c4 / c8; (4) **live VRAM**: with all experts on the card VRAM = file bytes (no change); with cold experts in the host pool,
the card holds the hot set, whose bytes rise +9–12 % (`bytesread.txt`) — again a frontier choice (smaller cold experts also mean more
of them per GiB of pool and cheaper link reads).

## 4. Options

### 4.1 Grouping routed tokens by bucket (all options)

Buckets must be **contiguous in sort order** so that one bucket = one range of `expert_offset` and class lookup is a range compare:
- **(a, recommended) sort order at load:** the loader declares each layer's experts bucket by bucket (tables in that order, like
  `protect`), and the scatter sorts rows in that order. Needs a scatter that takes an order (a permutation, generalizing `protect`):
  either a stock-radiance change to `moe_scatter` / `moe_scatter_inv` or KTQ's own scatter row. Router untouched; expert ids in
  stats / heat engine stay the model's (the container directory already maps them).
- (b) permute the router's output rows offline (zero runtime cost): breaks routers whose selection depends on expert position
  (group-limited routing, index tie-breaks; per-expert biases must move with them), and the TP4 `e mod 4` width classes. Only for
  plain softmax-top-k routers, if (a) is refused upstream.
- (c) a per-expert u8 class map read by `planes_of` (one scalar load a workgroup): works with any order, but then one launch per
  bucket cannot restrict itself to a range, and slot = rank within class needs a second map. Keep as the fallback for (a).

### 4.2 Option A — one launch per bucket (today's ops, reused)

Each bucket runs the existing op over its offset range (new params `e_lo`, `e_hi`: the unit scan covers only those experts; rows
outside stay untouched instead of zeroed). Rate stays a launch-time template choice, so every rate policy is the tuned one.
- Decode: +2 (B − 1) launches a routed layer (gate_up and down); a launch for a bucket the step did not route to still costs its
  ~2.5 µs (the host cannot know). Gemma-4-26B: B = 2 / 3 / 4 / 5 → +60 / 120 / 180 / 240 launches → +0.15 / 0.30 / 0.45 / 0.60 ms on
  a ~12 ms b1 step (+1.3 / 2.5 / 3.8 / 5 %). The prep / rotate work is not duplicated (each launch rotates its own rows), but
  `moe_ktq_down_gather` (down + gather + shared expert in one launch, qwen4 TP1) cannot run per bucket without a separate gather
  (+1 launch) or a non-deterministic accumulate.
- Prefill: units + prep + GEMM per bucket: +3 (B − 1) launches a layer, negligible against a 2048-token chunk (ms), but each
  bucket's grid is smaller and runs serially → tail effects on the cold bucket (many experts, few rows each). Measure.
- Complexity: low (range params, the bucket loop in the block).
- Kept gain: as the bucket count (table 3.1).

### 4.3 Option B — one launch, per-class rate (recommended)

Extend the class record with the class's rate and replace `c = e & 3` by a range lookup against `class_lo[c]` (B − 1 scalar compares;
slot j = e − class_lo[c]). Each workgroup already owns one expert's run, so its class and rate are workgroup-uniform:
- **B1, buckets in one rate band (first version):** `RateFrac` already reads m at run time (`ktqi_plan_tab.e[m >> 1]`), and one
  instantiation serves a whole band: m 18–62 (K 1.125–3.875, JOIN), 66–84 (K 4.125–5.25), 86–126. A layer whose buckets are e.g.
  K 2.25 / 2.875 / 3.75 runs **one kernel, no extra launch, no extra code**; cost = the frac-vs-int policy difference (integer K uses
  `RateInt`, whose addressing folds) and the per-class m read. Whether `RateFrac` (and its plan table) can serve integer m (m % 16
  == 0, today refused at launch) is an open question for keptn; if yes, B1 covers all K inside a band.
- **B2, buckets across bands or integer + fractional:** a workgroup-uniform switch over ≤ 2–3 rate policies inside one kernel. No
  extra launch; VGPRs = the max of the policies, code ×B, I-cache pressure, and the per-rate tuning keptn already found (cross-tile
  code prefetch x0.80–0.86 at K3, x1.01–1.02 at K4) must be per class at run time. Risk of spills (the reason #217 moved class
  records to the kernarg segment): gate with the spill / chain audits.
- **B3, fallback:** group buckets by band into ≤ 2 launches (option A between bands, B1 inside one).
- Kernarg: `KtqiMoe` is ~496 B with 4 classes (`planes_of` comment); + 4 × (m, class_lo) = 32 B fits under the 768 B AQL limit
  #217 fitted the kernels to (`cdafe6f`; ~270 B left). **More than 4 classes do not fit** (4 more 68 B records use it all): buckets × width classes (TP2 parity, TP4 mod4)
  need the class records in a device descriptor array (one `s_load` of ~70 B a workgroup; negligible) — a v2 item.
- Decode tiles, unit scan, K-split, epilogues, `down_gather`: unchanged (one launch, one scan over all experts). Prefill: unchanged.
- Kept gain: up to 4 buckets in v1 (0.89–0.92), any count with the descriptor array.

### 4.4 Option C — free per-expert K (comparison only)

Every expert its own rate. With a per-expert rate there is no class to share a table, and the core's "entries of a run agree on
dtype and extents" rule forbids a mixed-rate table: either a **radiance core change** (ragged weight tables) or C = number of distinct
K values a layer uses (7 on a 0.5 grid, 9 at K̄ 4, 13–17 on a 0.25 grid) as classes, i.e. option B with the descriptor array and,
for integer + fractional + several bands, a 3–4-way rate switch. Kept gain 1.00 vs 0.85 / 0.92 for 3 / 4 buckets; read bytes +19 %
vs +16 / +17 %. **Not worth its kernel and core cost** unless the measured per-expert costs show the bucket shares in §3.1 are far
too optimistic.

### 4.5 Memory layout

Stay **expert-major** (each expert's planes a movement unit; tables are pointer arrays), grouped **class-major only in the table
declaration** (bucket by bucket in sort order). No stacked per-class slab: it would pin experts together and break the host pool /
heat engine. The container needs nothing new for the weights — every expert tensor already carries its own ktqi encoding (rate);
today's loader refuses a layer whose experts' rates differ (one table, one rate), the V2 loader groups them. Whether such a file needs
a new stamp / capability flag so a KTQ-V1 runtime refuses it by name (it would fail in the layout hook today) is the user's call.

### 4.6 TP and expert placement

- **Width-sharded ETP (TP2 parity, TP4 `_mod4`):** every rank holds a slice of every expert, so per-expert K keeps ranks balanced by
  construction. Classes become bucket × width class (2B or 4B): over the 4-class kernarg budget → descriptor array (B with
  descriptors) or option A per bucket with today's parity / `_mod4` op inside each launch. With buckets sized in multiples of 4 experts
  (w264's cuts are multiples of 32) `e mod 4` stays balanced inside each bucket.
- **Expert parallelism (whole experts a rank):** per-expert K adds byte imbalance on top of routing imbalance (hot experts are both
  more routed and heavier): the placement should balance Σ u_e K_e per rank, not expert counts.
- **Host-placed cold experts:** a natural fit — cold buckets are the smaller experts, the pool holds more of them and link reads move
  fewer bytes. Breaks / needs checking in the core: the slab's "one expert unit of packing slack" and the prefetch ring's six unit
  slots assume one unit size a layer; with buckets size them by the largest unit (hot bucket, usually on the card anyway) or per bucket.

### 4.7 Shared experts

qwen4 / DS4.1-F shared experts (and Gemma 4's dense MLP arm) are separate always-active weights served by dense ops (or fused into
`down_gather`): they take their own K like any trunk tensor, at no dispatch cost, through the normal allocator. They are outside the
bucket count and outside the read-bytes argument of §3.2 (always read once a token).

## 5. Cost summary by bucket count (decode M = 1–16 with top-k routing; prefill grouped GEMM)

| buckets | kept gain (K̄ 3 / 4) | read bytes / routed token | A: extra launches a routed layer, decode / prefill | A: Gemma-4-26B b1 step | B: extra launches | B: extra metadata |
|---|---|---|---|---|---|---|
| 2 | 0.67 / 0.65 | +12 / +9 % | 2 / 3 | +0.15 ms (+1.3 %) | 0 | 2 × (m, class_lo) in kernarg |
| 3 | 0.85 / 0.82 | +16 / +12 % | 4 / 6 | +0.30 ms (+2.5 %) | 0 | 3 × … |
| 4 | 0.92 / 0.89 | +17 / +13 % | 6 / 9 | +0.45 ms (+3.8 %) | 0 | 4 × … (the v1 limit) |
| 5 | 0.95 / 0.93 | +18 / +14 % | 8 / 12 | +0.60 ms (+5 %) | 0 | descriptor array (> 4 classes) |
| free | 1 | +19 / +15 % | 12–32 (7–17 distinct K) | +0.9–2.4 ms | 0 | descriptor array + core change or ≥ 7 classes |

Launch costs assume 2.5 µs a chained launch (w322, 27B dense; MoE launches not traced yet) and 30 routed layers. The read-bytes
column turns into decode time only where the expert GEMMs are bandwidth-bound: Gemma's experts are 2.3 of its 12 ms b1 step, so
+12–18 % of their bytes is ≤ +0.3–0.4 ms (≤ +2.5–3.5 %) if fully bound, likely less at b1 (launch-bound). Prefill: weight decode is
30–47 % of the expert tiles, so higher-K hot experts cost a little more decode work per unit; launches are noise there. All of this
must be measured (§7).

## 6. Recommended first version

1. **Allocation first, kernel second** (v4.md B17's order): the fake-quant read on Gemma-4-26B-A4B with arms one-K-a-layer · 2 · 3 · 4
   buckets · 3 with a sensitivity top bucket · free, at equal file bytes **and** at equal read bytes, with per-expert costs from
   gradients (B15) rather than usage alone; keptn's v2 lessons carried in (router-weighted H_down, k_down ≥ k_gu). Kernel work
   starts only if 3–4 buckets show a real gain (KL CIs on the decide / confirm halves).
2. **Ops:** new KTQ-V2 MoE ops (names to agree with keptn, e.g. `moe_ktq2_gate_up` / `_down` / `_down_gather` / `_up`), same routing
   contract, params `n_bucket` (1–4), per-bucket `dtype` (rate) and `e_lo` (sort-order start), tables bucket by bucket (n_bucket
   classes). One launch a projection, option B1: one `RateFrac`-family instantiation a band, class rate read a workgroup; B2's
   multi-policy switch only if the allocation keeps asking for cross-band buckets. `n_bucket = 1` must equal today's op bit for bit.
3. **Scatter:** an order-taking scatter (generalized `protect`), §4.1 (a); the `protect` bf16 experts stay "last".
4. **Scope:** TP1 and expert-parallel first; TP2 / TP4 ETP with buckets (descriptor array) second; host pool with variable unit sizes
   after the core question is answered.
5. **Reuse from #217 (`_mod4`):** the kernarg class record and its uniform read (`ktqi_karg_cls`), variable class width, the class-
   aware scratch sizing; replace the fixed `e & 3` class function by a function of the op (mod4 for ETP, ranges for buckets). Do not
   change the V1 `_mod4` ops.

### Microbenchmarks that validate it (R9700, `test_moe --bench` + e2e)

- **M0 (no kernel):** fake-quant B17 read above; plus the usage profile's Σ u_e K_e per arm (read bytes) — decides whether to build.
- **M1 equivalence:** V2 op at n_bucket = 1 vs today's op: bit-identical outputs (all forms: F16 / dot / i8, decode and prefill),
  time within ±1 %, VGPRs / spills equal (res.sh, radisa, chain audit).
- **M2 bucket cost at fixed bytes:** n_bucket 2 / 3 / 4 vs 1 with every bucket at the same rate (pure overhead of the class / rate
  read), M = 1, 4, 8, 16 rows (decode) and 256 / 2048 tokens (prefill), Gemma-4-26B / qwen4 / hy4 shapes, hot and `--cold 32`.
- **M3 rate mixing:** buckets at different rates in one band (B1) and across bands (B2) vs per-bucket launches (A) at equal bytes:
  confirms B beats A at decode and that B2 does not lose occupancy (resource usage report, waves per EU).
- **M4 frac vs int:** today's op at K3 (RateInt) vs the band kernel at K 3.0 (if RateFrac takes integer m) or K 2.875 / 3.125:
  the price of serving integer buckets with the runtime-m policy.
- **M5 end to end (TP1, DFlash2 on):** decode c1 / c4 / c8 step and prefill 8k / 32k, uniform vs 3 buckets at equal file bytes and at
  equal read bytes, rocprofv3 trace (`trace322.sh` + `chainsum.py`) for the experts' share; drafter acceptance length.
- **M6 host pool:** `expert_tiered` with a fixed pool size, uniform vs buckets: link bytes a step, prefetch hit rate, step time.

## 7. Must be measured (not reasoned)

MoE kernels' roofline share and per-launch cost (w322 covered dense only; the ktqi MoE profiling pass in TODO.md does this first);
frac vs int rate policies in the MoE forms; whether bucket K differences show up in decode time at b1 (launch-bound) vs c8; prefill
tail effects of per-bucket launches; read-bytes vs measured expert time; the real kept shares with per-expert costs instead of usage;
the sensitivity top bucket.

## 8. Open questions for keptn

1. Can `RateFrac` (and `ktqi_plan_tab`) serve integer m, so one runtime-m kernel covers a band including integer K? What does it cost
   against `RateInt` in the MoE decode forms?
2. Would you take an order-taking `moe_scatter` (generalized `protect`) upstream in radiance, or should KTQ carry its own scatter row?
3. Class function: OK to make the `e & 3` / `e & 1` class pick a per-op function (ranges for buckets), keeping the V1 ops' bits?
4. Kernarg: how much room is left in `KtqiMoe` before RAD_CHAIN_KARG_OFF after #217, and would you rather move class records to a
   device descriptor array for > 4 classes (bucket × ETP width)?
5. `moe_ktq_down_gather` with buckets: fine as one launch under option B; any reason it would need per-class work?
6. Your 2–3-bucket shape (hot bucket a couple of steps up): from usage, or from sensitivity / the protected experts? Your Gemma-4-26B v2
   per-layer DP data (k_down ≥ k_gu) would make a good first per-expert cost source.
7. Host pool / prefetch ring with experts of different sizes in one layer: is that a core (Deadcode) change, and is it on anyone's list?
8. Would per-bucket rates need a new container stamp, or is a per-tensor encoding mismatch refused cleanly enough by V1 runtimes?

## A width per expert (dead neurons), 12-24
- **It exists for KTQ-V1:** keptn's `Ragged-KTQ-v1` (main, `common/ktqimport/include/ktqi_ragged_abi.h`, ops `moe_ktq_up_ragged`, `moe_ktq_down_ragged[_gather]`): 8 chunks of 64 experts, one rate a chunk, width in steps of 128, whole experts a card (not the width split of our HEPH kernels).
- **What there is to save on nemochonk Nano** (scan of the release, steps of 128): width split over two cards .46 / .54 / .65 GB at 3 / 3.5 / 4.25 bits, whole experts .58 / .68 / .82 GB; 95 % of it in the first eight expert layers. keptn measured .34 GiB for layers 5 + 12 alone; our count gives .354. **On the 422B it is 30+ GiB (keptn).**
- **keptn's experience on Nano:** taking layers 5 and 12 off native MXFP4 into KTQ-V1 improved wikitext-2 but hurt several agentic / tool slices and decode speed, so both stay native in his files. Check for HEPH: prices of the early layers in w515's map, on agent and tool documents apart.
- **Catch for HEPH in `down`:** 32 neighbouring input neurons share one MXFP4 exponent, no such group is dead as a whole, and closing the gaps mixes groups with different exponents. So `down` can't be compacted on the grid without a change to the exponent layout; `up` (one row a neuron, exponents along the inputs) can. That leaves about half of the numbers above, exact.
- In `down` the dead inputs already cost nothing in the Hessian, so the encoder may use their codes freely; how much that helps isn't measured.
- **Entropy coding instead (user's question, 12-24; counted on 7 layers x 12 experts):** the release's 4-bit codes hold 3.80 bits of information (9 to 10 % zeros; `down` of layer 5 30 % zeros and 3.43 bits, layers 9 / 12 22 % and 3.61), the exponents .02 to .09 bit a weight of the .25 stored. Lossless is therefore about 3.83 bits a weight against 4.25 native, 4.07 raw HEPH and ~3.82 for K 3.75, which is nearly exact at a FIXED rate. A variable-length code (rANS) must be decoded in sequence and breaks random access: expected to be several times slower in the expert kernels (not measured). Not worth it for the whole matrix.
- **For the dead neurons the entropy code is a mask:** 4,096 bits an expert (512 bytes) say which inputs of `down` exist; codes are stored without them, exponents by their original groups of 32. That stays exact on the MXFP4 grid, so `down` CAN be compacted after all; the price is putting the decoded codes back in place (a prefix count a group) in the kernel, cost unknown.
- **Closing the gaps by permuting neurons (keptn's way, no index at run time) is exact for `up` but not for `down`:** 2.7 to 4.2 % of the `down` weights end up off the grid, .10 to .14 % of the weight energy (measured on layers 5, 9, 12, 18, compaction in order, best exponent a group). Harmless for KTQ and small at K 3; with the mask it is exact.
