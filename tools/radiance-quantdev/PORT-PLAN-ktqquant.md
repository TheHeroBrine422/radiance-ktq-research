# Port plan: the native quantizer (`pr/exl3v3-native-quantizer`) into radiance-ktq `plugins/ktqquant` (w312, 2026-12-07; read only, nothing ported)


## Update for radiance 2.7.0 / ABI 49 (w328, 2026-12-10; the plan below is w312's, written against 2.6.0)

- **Base moved.** keptn `main` (`bf10375f`, r0.6.3) targets radiance v2.7.0, `find_package(radiance 49)`; `plugins/ktqquant` itself has not changed since
  `afe284d` except tests (a `rows=r16` head case under the Ricursive layout), docs and recipes. The port target is `main`, not `hero/performance-optimizations-2`.
  Table above: read "ABI 48" as 49; nothing else in the "where the two sides stand" table moved.
- **`rad_quant.h` (the quantiser ABI) is byte-identical between 2.6.0 and 2.7.0**, and `libquant/` is still in radiance's tree: items 1-5, 9 need no rebasing work for 2.7.0.
- **New in ABI 49: plugin options** (`rad_plugin_option_count` and friends, `RadModelMeta::options`, `plugin-options:` in the YAML, validated at `--check`). A kernel / arch
  plugin gets them in `init`; a quantiser is loaded by `rad-convert`, not the server, so it is not clear they reach `quantize` (check before relying on it). If they do, `k=`
  / `sigma_reg` / `calib=` stay recipe-line options (they are per weight pattern); only the run-wide ones (card ids, collector size B, the record-store directory) fit there.
- **Stock radiance 2.7.0 has no KTQ plugin at all** (`plugin/exl3import` left in 2.4.0): the patched build here (the series) serves a `ktqi` model only with keptn's oot
  plugins in `RADIANCE_HOME` (w328 used box2 w322's `home-b9`, keptn main, gfx1201 builds, the stock plugins symlinked from the patched install).
- **What should move into / be shared with keptn's tree:**
  1. `core/format/final_trunk.*` (manifest `final` lines, `manifest/0004`) re-implements the part of `ktq_src.cpp` / `ktq_quant.cpp` that maps a container weight to checkpoint
     projections and checks the trellis (rate, shape, suh / svh, stacking). Its role table (`kRoles`) covers the qwen35 dense trunk only (`model.language_model.layers.N...`,
     no MoE experts, no `ssm_ab`, no head / R16, no other architecture), where `ktqquant`'s `parse_name` / `prefix_for` cover every architecture. Best end state: the name
     map + trellis checks as one header-only unit in `common/ktqimport/` that both `ktqquant` and the core's manifest loader include (the radiance tree vendors keptn's
     `ktqi_encoding.h` / `ktqi_decode.h` already, `plugin/ktqimport/`), instead of two copies that drift.
  2. The vendored `ktqi_encoding.h` / `ktqi_decode.h` are copies of `bf10375f`: when keptn's `ktqi_encoding.h` changes (it dual-reads `exl3i` until r0.9.0, issue #71), the series'
     `manifest/0010` has to be refreshed; asking keptn to install these two headers with the SDK (`ktq_import_headers`) would let the build find them instead.
  3. `exl3.act.<weight>` vs `ktq.act.<weight>`: manifests / radmix still write the legacy act key (keptn reads it until r0.9.0); the manifest's `act` line and radmix should switch together
     (`ktq_act.h` has `ktq_act_key` / `ktq_act_legacy_key`).
  4. Items 10 (record store) and the `donor` idea: the manifest already serves records from any donor container; a record store keyed by (tensor, K, codebook, `kQuantizerVersion`) can
     therefore stay outside the plugin (a driver writing donor `.rad` files + manifests) with no radiance change.
- **Observed while testing (not ours):** the 27B EXL3-V3 containers carry the old DFlash drafter; on 2.7.0 + keptn main a server with the default speculation fails to start:
  `dflash_conv_quant_fp8 ... taps=2 ... -> taps == 4, have 2` (no kernel for that band). `num-speculative-tokens: 0` starts fine; `--kld-ref` / `--kld-record` runs never build the drafter.

### Where the two sides stand

| | our branch (radiance fork, 2.3.0, 12 commits) | keptn `plugins/ktqquant` (ABI 48 = radiance 2.6.x, branch `hero/performance-optimizations-2`, `afe284d`) |
|---|---|---|
| what it is | libquant quantiser `exl3v3`: 30 files, 5.2 kLOC (`lq_exl3v3*.{h,cpp,hip,hip.h}`, `tests/exl3v3/exl3v3_tool.cpp` 865 lines), writes the `exl3i` planes on the first card of `--gpus` | quantiser `ktqi` (alias `exl3i` to r0.9.0): an **importer**, no search. `quantize` copies a level directory's trellis into the planes (`src=DIR`) |
| ABI use | `encoding`, `row_block` = 0, `quantize` (one weight a call, mutex), `rad_quant_devices` (first id only), `calib=` option | `encoding`, `row_block` = 0, `quantize`, `decode` (`ktqi_decode_rows`, ktqi + legacy exl3i). No `rad_quant_devices`, no `calib=`, host only (`RadPluginInfo` kernel tag `"host"`) |
| encoding | `exl3i_encoding_make(m, mad, stacked, rows, cols)` | `ktqi_encoding_make[_r16]` — the same planes (codes / record / suh / svh / suh.1), scheme `ktqi` (legacy `exl3i` read) |
| name handling | none: a recipe line names the container weight, the Hessian is found by the container name's stem | `parse_name` / `prefix_for`: container name → checkpoint tensor (all architectures), stacked / sliced / fused forms, R16 |
| build | in radiance's tree (`libquant`, HIP + hipBLAS/hipSOLVER) | oot against an installed radiance (`find_package(radiance 48)`), `ktq_import_headers`, `ktq_import_c` object lib (`-ffp-contract=off`); HIP enabled at root only for gfx12 kernel plugins |

The encode half is the same format on both sides, so the port is a transplant of the encoder into the plugin, not a format change.
`encoding` already answers the same for import and for encode (it depends on rate, stacking, R16 and the shape), so **one**
`quantize` entry can serve both: `src=DIR` imports (today), `k=` + `calib=` encodes. Recommendation: one new quantiser entry
(`rad_quant_at(2)`, recipe name to be agreed with keptn, e.g. `ktqv1`) rather than overloading `ktqi`'s option table
(`src` is required there); the two share `parse_name` / `prefix_for` / `encoding`.

### Work items (S ≤ 1 day, M = 2–4 days, L = a week or more, one agent)

| # | item | effort | notes |
|---|---|---|---|
| 1 | **Code transplant + renames.** `lq_exl3v3{,_gpu,_pipe,_extras,_qtf2*}` → `plugins/ktqquant/enc/`; namespace `lq::exl3v3` → `ktq::enc`; `exl3i_*` → `ktqi_*`; `exl3_decode.h` helpers → their `ktq_decode.h` twins (`ktq_pos_to_tile`, `ktq_half_to_float` / `ktq_half_from_double`, `ktq_had128` all exist); `Options` / `Result` / `kQuantizerVersion` unchanged. Bytes must not change: gate = `exl3v3_tool tiles` + `tensor` on the 27B tensors identical before / after (the rename is the only diff) | M | mechanical but 5 kLOC; the identity gate is the work |
| 2 | **Shared codebook header (encoder ↔ `ktqi` decoder).** What is shared today: the constants `KTQI_MAD_A/B` live once in `common/ktqimport/common/ktqi_decode.h`, and the gfx12 kernels read them from there (`ktqi_rate.hip.h`, `embed_ktqi.hip`, `ktqi_rerank.hip`). What is not: the byte-sum / index (`ktqi_mad_sum`, `ktqi_codebook_value` are out-of-line in `ktqi_decode.c`; each kernel has its own `ktqi_mad_hash`), the rate mask / bit pattern / salt (`ktqi_mask` in the .c, `ktqi_mask_n`, `ktqi_d`, `ktqi_salt16` as `KTQI_HD` inlines in `plugins/ktqi/ktqi_plan.h` — a kernel-private header the plugin cannot include), and the encoder's own copies (`LQ_EXL3V3_MAD_A/B`, `lq_exl3v3_mad_sum`, `lq_exl3v3_salt`, `rate_make`'s mask, the f16 round, the table). Proposal: one header-only `common/ktqimport/include/ktqi_codebook.h` (C99 + HIP device, `KTQI_HD static inline`, no global state; includes `ktqi_decode.h` for A / B rather than redefining them): `ktqi_mad_sum`, `ktqi_mad_hash`, `ktqi_salt16`, `ktqi_mask_n`, `ktqi_d`, the f16 round, the table builder, `ktqi_cb_index/value`. The encoder's host and `.hip` code include it; `ktqi_decode.c`'s out-of-line functions become one-line wrappers (the `ktqi_decode.h` ABI and so the oracle's bytes cannot move); `ktqi_plan.h` and the kernels can re-point to it later (first step: a test that the header equals `ktqi_plan.h`'s functions and `ktqi_decode_rows` on all 65536 states and every rate m = 2..128). Keep the `kind` field (mad / cptc) in the struct but expose mad only (the record has no table plane). Port `exl3v3_tool selftest` (header vs oracle, rate masks, pack → `ktqi_decode_tile` round trips) into `ktqquant_test` | M | touches keptn's decoder contract → his review; `-ffp-contract=off` stays on every TU that includes it |
| 3 | **`quantize` path.** Whole weight (`row_block` 0, already ktqquant's), planes from `Result` (`record`, `suh`, `svh`, `suh1`); `rows=r16` → `Options::rows_r16` (the encoder permutes with `ktqi_r16_row`); stacked gate_up (`rows = 2n`) → split halves, `quantize_batch` of two items sharing the Hessian, `stack_gate_up` (suh / suh.1); one JSON proxy-error line per weight (stderr or `KTQ_REPORT=FILE`) | M | the name table decides which weights stack / slice (`ssm_ab`, `attn_qkvfg`, `ssm_in_*` slices …): quantizing those means quantizing a *concatenated* weight the container declares, which is what the container already hands the plugin — no per-arch code, but each arch needs one test weight |
| 4 | **`calib=` Hessians.** Port `lq_hess.{h,cpp}` (471 + 95 lines: `calib_stem`, `calib_resolve`, `calib_sum`, `calib_gram`; the `gram.r<rank>.<stem>.bin` tap files, domain 0, TP parts, own-vs-pooled expert rule) and the 5 helpers of `lq_common.h` (`declines`, `refuse`, `name_seed`, `LQ_CALIB_OPTION`, calib-miss counter + `rad_quant_calib_misses`). libquant's are not exported, so this is a copy (it only needs `rad_quant.h`) | S–M | **Hessian source is the catch:** the 27B Hessians we have are not `gram.*.bin` — they are the challenge's safetensors (packed upper triangle, `hessian_upper`) which `exl3v3_tool tensor` reads directly. Either a converter into `gram.*.bin` or a second reader behind `calib=`'s format. DS4.1-F's d100b Hessians are f64 safetensors (per-expert G3). Decide before the whole-model run |
| 5 | **`rad_quant_devices`.** Export the symbol; `card_open(ids[0])`; reject ids that are not there with the status the ABI wants; no host fallback (below) | S | one card; items 8 for more |
| 6 | **CMake.** A `KTQ_QUANT_CARD` option: `enable_language(HIP)` (root, like `KTQ_OOT_HIP`), `find_package(hipblas hipsolver)`, the card sources as `HIP_SOURCES` of `rad_add_plugin(ktqquant …)` (as libquant does), `LQ_EXL3V3_CARD=1`. Without it the plugin stays the host-only importer it is today (encode refuses: "give a card build"). The qtf2 units (`lq_exl3v3_qtf2_a0..a7f.hip`, 11 TUs, compile slowly) must use ccache and `rad_hip_rule_fixes` | M | keptn's root CMake only turns HIP on when a gfx12 kernel plugin is requested; the quantiser must not depend on that |
| 7 | **Standalone CLI `exl3v3_tool`** (`selftest`, `tiles`, `harness`, `tensor`, `batch`, `swj`; today built by `tests/exl3v3/build.sh` with hand-written hipcc lines, no radiance build needed). Port: replace the exl3i oracle by `ktqi_decode`, build it from the plugin's object library through CMake (`KTQ_BUILD_QUANT_TOOLS`, default OFF), keep `selftest` / `tiles` / `tensor` / `batch` and the research ones (`harness`, `swj`) out of keptn's tree if he prefers (they only need the plugin's static library) | M | it is also the only whole-model driver today (`tensor` over a checkpoint + Hessians, `batch` through `run_batches`); keep it working until items 9–10 exist |
| 8 | **Multi-card.** The plugin has one `Card*` behind a global mutex. Needs a `Card` per id from `rad_quant_devices`, an idle-card pick per call (rad-convert quantises small weights on threads and large ones one at a time), per-card memory budget (5 wide f32 matrices + two `[k,k]` per distinct Hessian: the 248k head and a 21504-wide down need checking per 32 GB card) | M | |
| 9 | **Batch path in the recipe.** `quantize` takes one weight, so the O(n)-per-weight launch overhead and the Hessian re-upload are paid per expert; `quantize_batch` wants B same-shape weights at one rate. Without changing the ABI: an in-plugin collector — `quantize()` parks the call, flushes at B same-shape / same-`k` entries or a short timeout, returns each caller its result. Works for MoE experts (rad-convert's threads) and degrades to a batch of 1 for trunk weights. The ABI route (a `RadQuantBatchFn`) needs radiance upstream and an ABI bump | M–L | measure rad-convert's actual concurrency on experts first; a collector with fewer producers than B only adds latency |
| 10 | **Record store** (the 11-20 decision: a cache keyed by (tensor, K, codebook, `kQuantizerVersion`), filled as a full ladder or lazily from a mix, `.part` → rename, resumable, proxy error kept beside each record; the manifest-load patch can serve records as donors). Not part of the quantiser ABI (one container a run): a driver in front of the plugin, or `exl3v3_tool store` | L | `Result` already is the record + its proxy error; the work is the key, the on-disk layout (the container's record layout and alignment so a manifest points at it), the hash check, concurrency and restart |
| 11 | **#117 block order** (residual-stream 128-block permutation = block act order for every reader, adopted 11-08: rxq `quant.block_order`). Absent here. Where it is applied decides the cost: if it is a checkpoint rewrite before quantization, nothing in the plugin; if it is inside the quantiser, a `perm=` option that permutes the readers' input columns and `H`'s rows / cols (and the writers' rows) | M (S if a rewrite) | needs the permutation file from rxq; readers / writers list per architecture |
| 12 | **C9 α** (per-family fixed-code gain refit on the writers, adopted 11-07, α* gdn_out 3, attn_o −1 / 0, down 0): a `alpha=` option applied after the refit, on the card, with the family constants from the recipe (recipe lines already carry per-pattern options) | S–M | gate: reproduce INDEX #112's 27B pair |
| 13 | **Per-group damping.** `sigma_reg` is a per-call option, so a recipe line per family already sets it; the release's table (#114: keep current) only needs generating into the recipe | S | recipe generation (`tools/quantize` / `ktq_recipe_check.py`), no code |
| 14 | **Not planned here, listed so they are not forgotten:** asym writers (C6 sibling-sequential Hessians: needs a forward pass through the partly quantized model per layer — L, outside the plugin), `swj` (needs MLP-input activations; `swj_fit` exists on the card, the activation feed does not — M), `hout_diag` (the output Hessian's diagonal; needs a source — M), tile CD at the release's setting (option exists, default 0) | — | |

### Shared-codebook header: what has to be true

Encoder and `ktqi` decoder must agree on (1) the constants `A = 0xD0474B`, `B = 0x2545F491`, `K_INV = fp16 0x1EEE`; (2) the index
function `bytesum(((state·A + B) mod 2^32) & 0x3F3F3F3F)` and the table `fp16((S − 126)·4·K_INV)`; (3) the salt of a 0-bit step
`(0x9E37·((i & 15) + 1)) & 0xFFFF` and the rate mask `ktqi_mask(m % 16)`; (4) the tile ring order (`pos_to_tile`) and the record
header: MSB-first ring, `m/2` little-endian u32 words a tile, table row t = weight rows [16t, 16t+16). Items (1)–(3) live in the
new `ktqi_codebook.h`; (4) is `ktqi_decode.h` (`ktqi_decode_tile`) and the encoder's `pack_tile` / `rate_make` must call the same
functions (today `rate_make` recomputes the mask itself; the `selftest` compares it with `ktqi_mask`). Test: all 65536
states, every rate m = 2..128, pack → `ktqi_decode_tile` → values equal the search's values.

### NVIDIA (HIP → CUDA through hipcc; no serving-runtime dependency)

What the current code does that a `HIP_PLATFORM=nvidia` build will not take, by file:

| where | blocker | fix | effort |
|---|---|---|---|
| `lq_exl3v3_gpu.hip` (5 calls) | `hipblasSgemm`, `hipsolverSpotrf` / `Spotrs` + `_bufferSize`, handle create / destroy; link `-lhipblas -lhipsolver` | on NVIDIA hipBLAS / hipSOLVER are wrappers over cuBLAS / cuSOLVER (same call shapes, same row-major / upper-fill use): link `-lcublas -lcusolver` (or call them behind a 5-function shim); CMake `find_package` per platform | S |
| `lq_exl3v3_qtf2.hip.h` | `__builtin_amdgcn_udot4` + `__builtin_amdgcn_is_invocable` (the unsigned byte dot) | `__dp4a(unsigned, unsigned, unsigned)` (sm_61+) behind one `KTQ_DOT4U8` macro | S |
| `lq_exl3v3_qtf2.hip.h` | `asm volatile("" : "+s"(x))` — the `s` (scalar register) constraint is AMDGPU only | macro: `"+s"` on AMD, `"+r"` on NVIDIA (it only hides a wave-uniform value from the optimiser) | S |
| `lq_exl3v3_qtf2.hip.h` | `#undef __shfl_xor_sync` + `#define … __shfl_xor` (HIP's convergence loop shim); `__builtin_bit_cast` of `half2` ↔ u32; `__builtin_expf`, `__builtin_popcount`, `__builtin_fmaf` in device code | keep the shim under `#ifdef __HIP_PLATFORM_AMD__` (CUDA's native `__shfl_xor_sync(0xffffffff, …)` is right); `memcpy` / `__half2_as_uint` for the casts; `expf`, `__popc`, `fmaf` | S |
| `qtf2` geometry | one workgroup a tile, 512 / 1024 threads, **64 KB of static LDS** for the cost buffers at KA ≤ 2 (`Qtf2Geom::lds`); 1024 threads × registers: RDNA4's budget, not NVIDIA's (65536 regs / 1024 threads = 64 each) | CUDA static `__shared__` is capped at 48 KB: use dynamic shared memory + `hipFuncSetAttribute(MaxDynamicSharedMemorySize)` (64 KB fits sm_80/86/89/90: 99–227 KB); check spills at 1024 threads and add an `nt = 512` variant; lane layout (state bits 10–14 per wave for distinct LDS banks) is wave32 = warp size, fine, but the banking tuning is RDNA's | M |
| bit identity | the fp16 search's codes must equal across vendors, or the quantiser's "same bytes on any machine" claim (`rad_quant.h` on `rad_quant_devices`) breaks: `half2` `fma` / `min` rounding, denormals, the `v_pk_fma_f16` vs `__hfma2` | compare `exl3v3_tool tiles --dump` outputs between an R9700 and an NVIDIA card (keptn rents NVIDIA); if a tile differs, fall back to the f32 reference search on NVIDIA (any codebook, bit-identical to `viterbi_host`, 2–13k tiles/s vs 48–88k) | M (test) |
| build | `--offload-arch=gfx1201` / `CMAKE_HIP_ARCHITECTURES` gfx12 only (`KTQ_OOT_GFX12_TARGETS`); `rad_hip_rule_fixes` carries ROCm clang flags | CMake `CMAKE_HIP_PLATFORM nvidia` + `sm_XX`; build the card code as its own `OBJECT` / static target outside `rad_add_plugin`'s HIP rules, link into the plugin | M |
| runtime | `rad_quant_devices` ids are HIP-runtime numbers (fine on NVIDIA HIP); the plugin `.so` then needs `libcudart` at load | the quantiser plugin is loaded by `rad-convert` only, not by a server: ship it as a separate `.so` flavour | S |
| not a blocker | the host side (`lq_exl3v3.cpp`: OpenMP, `-mfma`, splitmix64 signs, host Hadamard) is plain C++ | — | — |

No part of the encoder uses `hipcub` / `rocprim` / rocBLAS directly, no RDNA wave intrinsics beyond the four above, no `gfx`
macros. Estimated NVIDIA total: M–L, dominated by the shared-memory / register geometry and the cross-vendor identity test; it
cannot be tested here (RDNA4 only, maybe the 4070 smoke).

### Order I would do it in

1. Items 1, 2, 5, 6 + the identity gate (the plugin encodes one weight on a card, bytes equal to the fork's; S–M each, ~1–1.5 weeks).
2. Item 4 (Hessian reader, with the safetensors source decision) and item 3 (stacked / R16) — one whole 27B level through
   `rad-convert --quant` vs `exl3v3_tool tensor` bytes.
3. Item 7 (the CLI) in parallel with 8–9 (multi-card, collector) when MoE (35B-A3B) is the next target.
4. Items 10–12 when the ladder / lazy-mix flow is needed; 13 is recipe generation.
5. NVIDIA after the port is stable; start with the f32 reference search (works everywhere) and add the fp16 kernels.
