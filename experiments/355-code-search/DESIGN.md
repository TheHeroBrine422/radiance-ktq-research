# 355 — decode-code search: the design space (w355, INDEX #343)

Goal (user 12-12): decode codes that **dominate mad** — higher K_eff at equal decode time, or faster at equal K_eff — and the
full frontier in (quality, decode time, K, L), per K band, plus the smallest set of 2–3 codes that captures most of it (a
per-tensor / per-K code id in the record header costs one kernel path per code). This folder is the **search tool**; the
lead runs it (README.md). Nothing here is a hand-picked short list: only the op families below are hand-designed, every
parameter is swept or searched mechanically.

## 1. What mad costs and why (the bar)

mad (KTQ-V1, `common/ktqi_decode.h`): `q = bytesum(((s·0xD0474B + 0x2545F491) mod 2^32) & 0x3F3F3F3F) − 126`, s the 16-bit
trellis state. Its value is never materialised in the decode GEMV: `q·x = sudot4(h, x·0x01010101) − 126·x`, the `−126·x`
folded into a per-block bias (keptn's `ktqi_mad.hip.h`). Per weight on gfx1201: state extraction ~1.25 (one `v_bfe_u32` +
a quarter `v_alignbit_b32`), `v_mad_u32_u24` 1, `v_and_b32` 1, `v_dot4_i32_iu8` 1 = **~4.25 VALU** (#271: 4.3). Prefill
materialises int8 values with `v_sad_u8` (byte sum) + packing. The GEMV runs at 85–95 % of bandwidth from K2 (#271), so
at K ≥ 2 extra VALU is partly hidden; below K2, at batch, in prefill dequant and in small MoE shapes it is not. **The
arbiter is measured time** (gpu/), the VALU count only a model.

Headroom known before this search (all i.i.d. K_eff, L16 unless said):
- mad is within 0.001–0.006 bit of an ideal random 65,536-entry table (#262) → constants alone ("table luck") buy ≤ 0.006.
- Structure pays: stratified successors +0.011…0.017 (#262, table-based), CPTC +0.016…0.03 (K2…5), GF2 +0.018 / 0.028 /
  0.034 at K2 / 3 / 4 (#270) — all need a table load. **i8c** (mul1 byte sum of four 8-bit bytes → cubic warp → int8) is
  +0.007 / +0.012 / +0.012 / +0.013 at K2 / 2.5 / 3 / 4 (#270) with no table: **the marginal's shape is worth ~0.01 bit**
  (mad's four 6-bit fields give an Irwin–Hall marginal, excess kurtosis −0.30, reach 3.3 σ).
- Window: L20 +0.014…0.026, L24 +0.023…0.038 for every code (#270); not decode-identical as shipped (no L field).
- Pair codes (V = 2: one state, two weights) halve the decode ALU but lose 0.024 bit at K2, 0.07 at K3 (#271); the loss
  is the two-field (triangular) marginal (#262).

So a dominating code has to buy **structure** (successor / predecessor geometry) or **marginal shape** with ≤ ~1–2 extra
VALU, or keep mad's quality with fewer VALU (multi-weight decode).

## 2. The program space (`src/prog355.h`)

A code is a straight-line program on the state s (L ≤ 24 bits) — every op is one or two gfx1201 VALU instructions with
compile-time constants; the same C++ function is the CPU table builder, the enumerator's code and (as a `constexpr Prog`)
the GPU decode, so a finalist is a code-gen parameter.

```
u = s >> I                                 hash input; I = 0..4 drops the newest bits (read by flip / addc / xors)
t = u·A + B                                v_mad_u32_u24, A < 2^24, B 32-bit                                    [1]
t = op_j(t, s), j = 0..2, each one of:
  addc  a C : t += (s & (2^a − 1))·C        new bits × a 2nd multiplier: v_bfe_u32 + v_mad_u32_u24             [2]
  flip  a X : t ^= −((s >> a) & 1) & X      sign / complement by one state bit: v_bfe_i32 + v_xor (+ v_and)      [2 | 3]
  xsr   a   : t ^= t >> a                   v_lshrrev + v_xor                                                    [2]
  xsl   a   : t ^= t << a                   v_lshlrev + v_xor                                                    [2]
  rot   a   : t ^= rotr(t, a)               v_alignbit + v_xor                                                   [2]
  addsl a   : t += t << a                   v_lshl_add_u32 (linear: a multiplier change)                         [1]
  remad a C : t += bfe(t, a, 24)·C          v_bfe_u32 + v_mad_u32_u24 (carry-nonlinear re-hash)                  [2]
  xors  a   : t ^= s << a                   v_lshlrev + v_xor (re-inject raw state bits)                         [2]
terminal:
  bs   M    : w = t & M                     v_and; GEMV: sudot4(w, x-broadcast) as mad; prefill: v_sad_u8        [1 + sum]
  perm M T  : w = v_perm_b32(T, t & M)      8-entry byte LUT (T[i] ≤ 63) on 3-bit fields: shaped fields           [2 + sum]
V = 1: q = bytesum(w) − OFF ;  V = 2 (pair): q0 = b0 + b2 − OFF0, q1 = b1 + b3 − OFF1, one sudot4 against (x0, x1, x0, x1)
```

- **Masks M** (bs): each byte a field of w bits at shift p (value = field·2^p), any combination whose byte-sum range fits
  int8 (V = 1: Σ max ≤ 254; V = 2: per value) — 594,326 masks at V = 1, 734,449 at V = 2. Field widths / weights set the
  marginal's shape (four 6-bit fields = mad's Irwin–Hall; unequal or weighted fields change kurtosis and reach).
- **perm** gives each field an arbitrary 8-level distribution (T) at +1 VALU: the cheap route to i8c-like marginal shaping.
- **flip** on a dropped bit (I ≥ 1, a < I) with X = all ones makes the 2^k successors of a memory **antipodal pairs**
  (q(s ^ 1) = −q(s) exactly: checked in `cs355 selftest`) — partial stratification; partial masks flip a byte subset.
- **addc** with I ≥ 1 decouples the new bits' multiplier from the hash's: with "strided" C (every byte a multiple of
  64 >> a) each 6-bit field steps by a stride over the successors (a comb per field, mod 64) — the cheapest table-free
  stratification candidate; random C is also sampled.
- **xsr / xsl / rot / remad / xors** are nonlinear mixes: controls for "table luck" (expected ≈ random bound) and
  partners for the structured ops.
- **V = 2** (pair) codes: the speed family (≤ 2.6 VALU a weight).
- Integer values in [−127, 127] by construction (`prog_valid`): every code feeds the int8 paths (user 12-05: no wider codes).

**Structures** = (V, terminal, op kinds in slots 1–3, I > 0 or not); `cs355 structs cap=4` enumerates every structure with
≤ 4 extra VALU over mad: **360** (extra 0: 2, 1: 4, 2: 24, 3: 64, 4: 266; 146 v1-bs, 34 v1-perm, 146 v2-bs, 34 v2-perm).
Per structure the **discrete grid** (I, shift amounts, flip bit / mask, addc width / C style, terminal mask or selector
+ table style) is a mixed radix (`space355.h struct_radix`): 7.4·10^12 points in total; **continuous** parameters (A 2^24,
B 2^32, C 2^24, T 2^48) are drawn at random. Exhaustive where feasible: the mask grid of the no-op structures is swept
completely (phase AM, 1.33 M programs); any structure whose grid is ≤ n_A is swept in order; the rest is random + local
search, with coverage (distinct grid points / grid size) reported per structure (agg355.py).

## 3. Scoring

**Stage A** (closed form, ~10 ms a program on colo, `cs355 stageA`): the L16 value table's mean / sd / excess kurtosis /
reach / distinct levels / W2 distance to N(0,1); for k = 2..5 the expected 1-step error of N(0,1) quantised to one memory's
2^k successor values (`s1_k`: successor spread / stratification), the same for the 2^k states that merge into one memory
(`p1_k`), and the correlation of a value with its successors' mean (`rho_k`). A ridge **predictor** of the B0 ΔK_eff
from these is fitted on random calibration rows (half fit, half judge; R² / Spearman / top-5 % recall reported) and ranks
stage A; a random 10 % control share always goes to B0 to measure what the predictor misses. Probe (colo, 30 cap ≤ 2
structures × 12 random programs, 64 tiles): test-half Spearman 0.93 (K2) / 0.96 (K4) — it separates poor from good codes;
its resolution near mad is what the control share measures.

**Stage B** (`cs355 keff`): K_eff = −log4 D of a Viterbi-encoded i.i.d. N(0,1) source, 256-weight tail-biting tiles,
exact (L16 / L20) or beam (L24), K = 2, 2.5, 3, 3.5, 4, 5 (ktqi's rate patterns: K.5 = KA, KA+1 alternating). Engine =
w277's `bt.cpp` (#270), int16 tables, AVX-512 / AVX2: **mad, i8c and GF2 reproduce w277's per-tile D bit for bit** (colo,
K2 / 2.5 / 3 / 4, 128 tiles). One global scale per (code, K, L): parabola in log scale over a grid around the rate's centre,
extended when the optimum sits on an edge (B1E). Tile sets: B0 = seed 555 tiles 0–63, B1 = seed 555 tiles 1000–1511 (both
selection), **B2 / LX = seed 777** (fresh; never used to select) with per-tile D → paired ΔK_eff vs mad with a 90 % tile
bootstrap CI (±0.001 bit at 4,096 tiles; the brief's bar ±0.003).

**Local search** (`cs355 mutate`): one-move mutants of the B0 elites (constants: 1–3 bit flips; shifts / bits ±1..3;
masks: a valid mask sharing 3 bytes; perm tables: one entry ±1..4), G generations, judged on B0 tiles, confirmed on B1's
other tiles, finals on seed 777 (selection shrinkage visible as B1 → B2).

**Window L**: every program is L-generic (the hash reads ≤ 24 bits: L − I ≤ 24). The top finalists + mad / i8c run at L20
(exact; scale picked on 128 selection tiles) and L24 (beam 2^16), reported vs mad L16 and vs mad at the same L, with
encode cost (window evaluations: exact L20 = 16×, L24 = 256× mad L16; beams 2^14–2^16 keep ≥ 80 % of the gain, #270).
**L > 16 needs the format's L field and a kernel change** (exl3i / ktqi read 16-bit states: #270).

## 4. Decode time (`gpu/bench355.hip`)

Four model kernels on gfx1201 (c1 GEMV, c8 GEMV, prefill = decode-to-int8 tile + `v_wmma_i32_16x16x16_iu8`, MoE = 8 small
experts a launch), each templated on the code (constexpr program → straight-line code) and checked against the CPU
reference (decode table on all 65,536 states, GEMV 1 / 8 rows, prefill tile GEMM: exact integer equality) before timing.
Weights rotate through ≥ 768 MB (no Infinity-Cache hits). mad in this harness on dad1 (RX 9070 XT): c1 gate_up K2 97 µs /
K4 150 µs vs the production kernel's 86.7 / 150.4 µs on the same card (#271) — the K4 (bandwidth) point is exact, K2 is
12 % slower (the harness extracts windows with one ubfe / alignbit a weight instead of production's run-of-4 form).

Fidelity limits: the layout is a per-row bit stream (production: 256-weight tile rings in WMMA fragment order); the c8 kernel
is LDS-bound on the activation words in this harness (V = 1 codes all ≈ mad there; the pair code's ×1.9 is fewer activation
reads, not decode) — c8 needs a production-kernel confirmation. **Drop-in confirmation path:** every V = 1 byte-sum / perm
program keeps mad's GEMV form, so in keptn's kernels it is a replacement of `ktqi_mad_hash(s)` (`plugins/ktqi/ktqi_rate.hip.h`)
by `prog_word(P, s)` plus the bias constant (126 → OFF) in the producer / `ktqi_fin8` (S + 2 → S + 128 − OFF); V = 2 needs
the pair layout (#271's producer xb form).

## 5. Dominance rule (pre-registered, from the brief; agg355.py applies it)

Per K: a code dominates mad if (a) ΔK_eff ≥ 0 and every measured time ≤ mad's, or (b) ΔK_eff > +0.01 bit at ≤ 1.02× mad's
time on every bench, or (c) every time ≤ 0.9× mad's at ΔK_eff ≥ −0.002. ΔK_eff: the B2 lower CI bound for (a) / (b), the
point estimate for (c). Times: the GPU bench's four kernels at that K (all shapes), on box2's R9700.

## 6. run2 (w359, INDEX #347): multi-weight decodes at ≤ 5 VALU a weight, and a small-LUT terminal

Why (user 12-13): run1 found nothing that dominates mad; one-weight codes at ≤ 5 VALU are exhausted (best +0.002 bit at zero extra
ops). Pair codes (V = 2) were capped at 4 extra ops and lost 0.02–0.16 bit but run ~2× faster at batched decode. run2 searches the
multi-weight region with the hand-count cap **VALU a weight ≤ 5.0** (hard filter on every program, `valu_max`), plus (lead 12-13) a
**small-LUT terminal** (QTIP HYB-style hash → table, extended to 4-D). run1 stays reproducible bit for bit (§6.6).

### 6.1 V = 4 trellis semantics
One state, four weights. A step reads **4K bits** (K = 2 / 2.5 / 3 / 3.5 / 4 → 8 / 10 / 12 / 14 / 16; K.5 rates are integer
steps at V = 4, no alternation), the state is the L-bit window ending at the step's last bit, so the **memory is L − 4K bits**
(L16: 8 / 6 / 4 / 2 / 0 at K2 / 2.5 / 3 / 3.5 / 4 — K4 at L16 is a plain 16-bit 4-D VQ, no trellis). V = 2 in comparison: 2K bits a
step, memory 16 − 2K (12 / 11 / 10 / 9 / 8); V = 1 (mad): 16 − K. Tile = 256 weights = 64 steps; tail-biting = the same two-pass
heuristic (free pass on the tile rolled by half → memory at step 32 → pass constrained to start / end there). The encoder takes a
**generic exact step** (`trellis355.h`): any V ≤ 4, k ≤ 16, memories narrower than a step (Wn < k: every previous memory reaches
every new one), 16-bit back pointers; same visiting order / strict-< tie rule as the scalar step (selftest: brute force on tiny
rings incl. Wn < k and Wn = 0; on V ≤ 2 bit-identical to the scalar step); an AVX2 / FMA version for V = 4 (8× faster). Beam stays V ≤ 2.
GPU layout: state j of a 64-weight block ends at bit (j + 1) · 4K; 16-bit window as V = 1 / 2; activations packed (x0, x1, x2, x3).
**L > 16 is the format's L field (#270)**; prior: w260 (#254) FITQ V = 4 codes never reached mad L16 at K2 / K3 even at L28–32 (−0.025 /
−0.075 bit), so V = 4 is a speed family, not a quality one.

### 6.2 Value function: W terminal words
`t` (hash after the ops) is word 0; words 1..W−1 derive by one kind a program (`prog355.h`): **madu** `u·A_j + B_j` [1 VALU],
**madt** `(w_{j−1} mod 2^24)·A_j + B_j` [1], **madh** `((w_{j−1} >> a) mod 2^24)·A_j + B_j` [2], **rot** `rotr(w_{j−1}, a)` [1]. Every
word is masked (byte-sum fields, per-word mask) or perm'd (shared table T, per-word selector); value v = Σ over words of the bytes
i ≡ v (mod V) − OFF_v. GEMV: one `sudot4` a word against (x0..x3) (V = 4) / (x0, x1, x0, x1) (V = 2), accumulated; prefill adds the
words (per-value byte sums ≤ 254 never carry) and packs. So **V = 4 with 4 words of 6-bit fields gives every weight mad's
Irwin–Hall marginal** at 13.25 VALU a state = 3.31 a weight, and **V = 2 with 2 words** does the same for pairs at 3.63 (run1's pair
codes had the 2-field triangular marginal that #262 blamed for their loss). Hand count a state: 1.25 extraction + 1 mad + ops +
Σ word derivations + W · (and [+ perm] + sudot4); / V. Masks: per-word lists with W·S_v ≤ 254, ≥ 30 (S_v = value v's field maxima
in one word); a grid digit picks word 0's mask and whether the other words share it or draw their own.

### 6.3 LUT terminal (lead 12-13)
`idx = (t >> lsh) & (2^lb − 1)` indexes a table of 2^lb entries × V int8 values (lb 8–12, **table ≤ 4 KiB**: V = 2 lb ≤ 11, V = 4
lb ≤ 10), kept in LDS (stored q + 128, offset 128: the GEMV keeps mad's unsigned-word sudot4 + folded bias). Cost a state: bfe + address
+ sudot4 = 3 VALU + 1 mad + 1.25 extraction (+ ops) and **one LDS read** (ds_read_b32 / u16) → V = 4: 1.31 VALU + 0.25 LDS reads a
weight; V = 2: 2.63 + 0.5. The table contents are **fitted, not searched** (`cs355 lutfit`): Lloyd / k-means on Viterbi-encoded
N(0,1) tiles (encode with the current table, each entry ← the mean of the targets of the states that index it, int8 grid rescaled each
round; rounds = 8, 2,048 fit tiles = seed 555 from 200,000: ≥ 128 targets an entry; 128 tiles overfit badly: in-sample +0.2 bit, fresh
tiles none). A table is fitted **per rate** (and per L). Only the hash / index extraction is brute-forced (stage A with a fixed
stand-in Gaussian table: the index map's successor spread / distinct-successor share). GF2 (#270 / #276: 4 KiB per-weight table,
×1.5–2.4 slower than mad as shipped) is the reference table code.

### 6.4 Stage A (feat=2) and the structure space
V ≥ 2 rows add Monte-Carlo V-dimensional features at k = V·K bits a step (K = 2..5, k ≤ min(L, 20)): `s1_K` = −log4 of the
per-dimension error of N(0, I_V) targets quantised to one memory's 2^k successor vectors (values standardised × base_scale(K)),
`p1_K` the same for the 2^k states that merge into one memory, `nd_K` = distinct successor vectors / 2^k, `rho_2` = mean |in-state
correlation| over value pairs, `lds` = LDS reads a weight (~30 ms a program on the VM, ~40–60 on colo; MC budget 2^21 terms a rate). `cs355 structs family=run2`: **908
structures** at VALU ≤ 5.0 (V = 2 one-word: 538 = run1's 180 + the extra-5 ones; V = 2 two-word: 44; V = 2 LUT: 13; V = 4: 312
multi-word + 13 LUT + the one-word control `v4-bs-x-x-x`); op cost caps: V = 2 ≤ 6 (binding: VALU), V = 4 and LUT ≤ 2 (without
them V = 4 has ~19,000 structures, almost all hash variants on top of the word layouts). Op slots stay 3 (they reach the cap at V = 2:
2 + 2 + 1; only V = 4 with ≤ 2 words could spend more).

### 6.5 Dominance rule
Unchanged (§5, pre-registered). Times: the GPU bench's kernels at that K; the LUT codes' LDS reads are inside the measured time
(prefill shares the LDS with its GEMM tiles). c8 in this harness is LDS-bound on activation words (§4): V = 2 / 4's c8 gain is mostly
fewer activation reads and needs a production-kernel confirmation.

### 6.6 run1 reproducibility (checked on colo, `scripts/regress_run1.sh`)
Selftest 0 failures; mad / i8c / GF2 reproduce w277's per-tile D (11 arms × 128 tiles, max |dD| = 0); 12 run1 B2 chunks (V = 1 and
V = 2 finalists, K2 / K4) reproduce their first 64 per-tile D exactly; 4 run1 stage-A chunks (3 A + 1 AM) and the LS g0 mutants
regenerate byte-identical.
