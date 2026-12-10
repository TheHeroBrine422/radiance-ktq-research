# radiance quant-dev build: stock radiance 2.7.0 + two patch series

Quant builders (the search, the allocation loop, the QAD / healing runs) need a few things serving does not: serve a mix
straight from a manifest, read per-document KL while a run goes, record references from a server. Upstream will probably not
want them, so they live here as patch series on stock radiance. **Serving keeps using stock radiance (or keptn's
radiance-ktq); this is the build the quant tools run.**

Both series are the radiance fork's `pr/manifest-load` and `pr/kld-tools` (written on 2.3.0), rebased onto 2.6.0 (w312) and then
onto **2.7.0** (w328, INDEX #314; the 2.6.0 series is in git history at `108b3874`).

| | |
|---|---|
| upstream | `https://codeberg.org/StillDeadcode/radiance`, tag **`v2.7.0`**, commit **`d6be929d0909c6ef37e20951bf8b53e0c6a8d6b4`** (Plugin ABI 49) |
| `manifest/` | 10 patches: serve a mix from a manifest, `rad-info --weights-dump`, `final` lines in the `ktqi` scheme |
| `kld/` | 9 patches, applied after `manifest/`: `--kld-progress`, `--kld-serve`, sparse rows, vision KL |
| resulting tree | `8734086b5ce2722de6ee7f061f17b7429ee6df97` (`build.sh` checks it) |
| rebased heads | radiance fork `/workspace/forks/radiance-hero` (worktree `radiance-w328`): `wip/w328-kld-full` (both series, 19 commits, head `a6e57649`) |

## Build

    git clone https://codeberg.org/StillDeadcode/radiance && git -C radiance checkout v2.7.0
    tools/radiance-quantdev/build.sh /path/to/radiance [BUILD_DIR]          # applies manifest/ then kld/, builds
    CMAKE_ARGS=-DRAD_WITH_HIP=OFF NO_BUILD= tools/radiance-quantdev/build.sh ...   # host backend only

`build.sh` refuses a checkout that is not at `d6be929d` (or already at the patched tree), applies the series with
`git am --3way` on a branch `quantdev-2.7.0`, compares the resulting tree with the one the series were exported from, then runs
`cmake -G Ninja` and `ninja`. Environment: `CMAKE_ARGS`, `JOBS`, `NO_BUILD=1` (apply and verify only).
For a card build add `-DRAD_GPU_TARGETS=gfx1201` (the HIP backend is on whenever hipcc is found; w328 built with `-DRAD_BUILD_TESTS=ON`).

By hand: `git checkout -b quantdev v2.7.0 && git am --3way tools/radiance-quantdev/manifest/0*.patch tools/radiance-quantdev/kld/0*.patch`.

## Reproducing (the check)

`git am` of both series on `d6be929d` gives the tree `8734086b...`, the tree of `wip/w328-kld-full`, **commit by commit** (all 19 trees equal;
the commit hashes differ because `git am` writes the applier as committer). Done on the VM (`build.sh` with `NO_BUILD=1`) and the
sources of the dad1 build were `git archive` of the same head.

## What changed underneath, 2.6.0 -> 2.7.0 (w328)

- **Plugin ABI 48 -> 49** (`rad_abi.h`: control-vector limits, steering modes, plugin options). Nothing the series touches.
- `core/place/mover.cpp`: a new `#include "../runtime/wtab.h"` beside manifest/0003's `radfile.h` (both kept).
- `core/engine.cpp`: 2.7.0's think-exit rows (`issue_think_exit_rows`, a boost on the sampler's own rows, no extra rows) sit beside
  kld-serve's scored rows (`issue_kld_rows`, rows after `so.n_rows`); both kept, think-exit first. No other conflict.
- Everything else applied as it was.

## What changed in the series for 2.7.0

- **`ktqi` replaces `exl3i` in the manifest's `final` lines (new `manifest/0010`).** The entry's quantizer and encoding scheme are `ktqi`
  (keptn's canonical name since the rename; `exl3i` stays readable as the legacy alias, `ktqi_encoding_is` / `ktqi_encoding_read_r16`).
  The four copied `plugin/exl3import` headers are replaced by keptn radiance-ktq's `ktqi_encoding.h` + `ktqi_decode.h`, verbatim, under
  `plugin/ktqimport/` (source commit `bf10375f`, `common/ktqimport/{include,common}`); only `exl3_act.h` stays under `plugin/exl3import/`.
  **The act key is unchanged** (`exl3.act.<weight>`, as `tools/mix/radmix.cpp` writes it; keptn reads it as the legacy alias, `ktq_act.h`),
  so a manifest and radmix still make the same bytes. A `final` line that names a codebook other than `mad` is refused (the one codebook).
  `format_test` gains `a_final_line_serves_a_trunk_weight_as_the_ktqi_scheme` (record regrouped from the trellis, suh / svh bytes, scheme,
  transform, the legacy-scheme read, refusals): the `final` path had no test before.

## Patches

### `manifest/` (`pr/manifest-load`)

| patch | what |
|---|---|
| 0001 | the four `exl3import` headers `core/format` reads, back in the tree (w312, 2.6.0; 0010 swaps three of them for the `ktqi` ones) |
| 0002 | `RadFile::open` takes a **manifest**: a text file, first line `base PATH`, then radmix's mixfile lines (`<weight> <donor>`, `add`, `drop`, `act`). The image radmix would write is built in memory, each weight's bytes mapped from its donor file (no packing). `rad-info --image-dump` writes the image for the identity check |
| 0003 | `is_container` takes a manifest; the loader's direct (O_DIRECT) reads go through `RadFile::open_direct` / `read_direct`, one reader per donor; the mover's file tier refuses a manifest |
| 0004 | `<weight> final DIR codebook=CB [rate=K]` lines: an exl3i trunk weight served from a quantiser's `final/` directory with no pack (`core/format/final_trunk.*`) |
| 0005 | `engine_bringup`: the direct reader's lock is declared before the fill that takes it (build fix of 0004's port) |
| 0006 | `main`: the soft fd limit raised to the hard one (cap 65536): a manifest over ~600 donors opens one descriptor per donor |
| 0007 | `rad-info --weights-dump OUT [--only NAMES]`: every entry's identity (name, quantizer, options with `src=` masked, encoding, shape, layer / expert / slot, plane bytes) |
| 0008 | `final_trunk`: `config.json` / `stamp.json` read through `rad::Json` (2.2.0's `util/json.h`) |
| 0009 | `final_trunk`: mad is the one exl3i codebook (the stamp's `mad` or `hash`) |
| 0010 | **new (w328, #314)**: `final` lines write the `ktqi` scheme / quantizer (`exl3i` readable as the alias); `plugin/ktqimport` headers (keptn's, verbatim) replace the copied `exl3i` ones; `format_test` covers a `final` line |

### `kld/` (`pr/kld-tools`)

| patch | what |
|---|---|
| 0001 | **`--kld-progress FILE`**: `--kld-ref` appends a JSON line per document as its last position is scored (`doc`, `source`, `row0`, `rows`, `kl_sum`, `top1`, `kl_off`, `t`) and the document's per-position KL (f32) to `FILE.kl`. Report and rows unchanged. The early-stop hook for the mix search |
| 0002 | vision KL mode: corpus `media` + `score_tail`, manifest `media` / `media_at` |
| 0003 | `kld_test`: progress lines parsed with `rad::Json` |
| 0004 | the sparse top-k row as `kld_top_row`, shared by `--kld-record --kld-top` and its callers |
| 0005 | `--kld-serve`: per-request jobs and a per-tag golden store (`core/kld_serve.*`) |
| 0006 | `--kld-serve DIR` / `--kld-serve-rows N`: a request may carry `record`; the server scores its whole sequence in one pass and commits the rows to the tag's golden |
| 0007 | `--kld-serve` end to end on the host backend (`engine_e2e_test`, `kld_serve_test`) |
| 0008 | docs: TOOLS.md section, `scripts/kldgold.py` (validate / merge sparse references), `DESIGN-kld-serve.md` |
| 0009 | `kld_serve_test`: the file reader is `slurp` (2.3.0's `rad::read_file` made `read_file` ambiguous) |

## Tests

**2.7.0, dad1 (w328, 2026-12-10)**: HIP build for gfx1201 (`-DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=ON`, 1437 targets, 0 failures, installed to a
prefix), RX 9070 XT 16 GB, keptn radiance-ktq main's plugins (`bf10375f`, ABI 49) as the oot RADIANCE_HOME. Everything is in
`experiments/314-quantdev-2.7.0/` (scripts, data, logs).

| | result |
|---|---|
| `ctest -R 'kld_test\|kld_serve_test\|config_test\|format_test'` | 6 / 6 pass (`format_test`: 69 cases, 2635 checks, incl. the new `final` line case) |
| `tests/engine_e2e_test` (from the build dir) | **74 cases, 2207 checks, 0 failures**, 5 skipped (fixtures not present); 4 `kld_serve_*` cases pass |
| `ctest -LE 'gpu\|oot' -j6` (before the test fix below) | 261 tests: 253 pass, 7 skipped (no device fixtures), 1 failed: `engine_e2e_test` (`kld_serve_scoring_passes_survive_preemption`) |
| `ctest -L e2e -j5` (after the fix) | 5 / 5 pass |
| manifest on the card, 27B 2.00 bpw, 20 documents | identity manifest, mix manifest vs radmix container, `--kld-progress` run: whole-model KL and every `.rows` byte identical |
| `--kld-serve` on the card | greedy logprobs identical with / without the flag; recorded golden vs `--kld-record`: mean KL 7.3e-6 (rounding level) |

`kld_serve_scoring_passes_survive_preemption` asserts the server preempted at least once; on a fast quiet host the six passes often do not overlap
in the pool (rows were equal every time, only that count was 0; 3 of 6 standalone runs failed). The test now records another round under its own tag
until the server has preempted (up to 8 rounds, every round's rows checked): 10 / 10 standalone runs pass. This is `kld/0007`.

**2.6.0, box2 (w312, 2026-12-07; host backend `-DRAD_WITH_HIP=OFF`; superseded)** — logs in `data/w312-quantdev/`: 74 cases / 1987 checks / 0 failures; the host
`ctest -LE 'gpu|oot'` failures (`device_test` link in a no-HIP build, `images_test`, `quant_test`, `recipe_test`, `text_test`, `videos_test`, four kbench fixtures)
were identical on plain 2.6.0; none of them fails in the HIP build on 2.7.0.

    ctest --test-dir BUILD -R 'kld_test|kld_serve_test|config_test|format_test'
    (cd BUILD && tests/engine_e2e_test)          # RAD_TEST_FILTER=name for one case
    ctest --test-dir BUILD -LE 'gpu|oot'         # every suite that needs no card (~10 min on dad1 with -j6)

Not run: the `final` line on a real 27B level directory (none on dad1; the host test builds a synthetic one), TP2, the head-kernel-band byte check at
large M (the greedy request was a ~150-token prompt), `kld-serve` cost numbers (`DESIGN-kld-serve.md` items 3 and 4).
