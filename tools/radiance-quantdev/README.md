# radiance quant-dev build: stock radiance 2.6.0 + two patch series

Quant builders (the search, the allocation loop, the QAD / healing runs) need a few things serving does not: serve a mix
straight from a manifest, read per-document KL while a run goes, record references from a server. Upstream will probably not
want them, so they live here as patch series on stock radiance. **Serving keeps using stock radiance (or keptn's
radiance-ktq); this is the build the quant tools run.**

Both series are the radiance fork's `pr/manifest-load` and `pr/kld-tools` (written on 2.3.0), rebased onto 2.6.0.

| | |
|---|---|
| upstream | `https://codeberg.org/StillDeadcode/radiance`, commit **`9daa52a91e309dd98982d2e9cb3209eae2bbc734`** (`docs: bring README, spec.md, and docs/ up to date with 2.6.0`; one commit after the `v2.6.0` tag `63965a4e`) |
| `manifest/` | 9 patches: serve a mix from a manifest, `rad-info --weights-dump` |
| `kld/` | 9 patches, applied after `manifest/`: `--kld-progress`, `--kld-serve`, sparse rows, vision KL |
| resulting tree | `cf154c1797e1560eeaac821622eb3386ac3ba72a` (`build.sh` checks it) |
| rebased heads | radiance fork `/workspace/forks/radiance-hero`: `wip/w312-kld` (both series, 18 commits), `wip/w312-manifest` (first 9), `wip/w312-kld-stock` (the kld series alone on stock, 9 commits; applies without `manifest/`) |

## Build

    git clone https://codeberg.org/StillDeadcode/radiance && git -C radiance checkout 9daa52a9
    tools/radiance-quantdev/build.sh /path/to/radiance [BUILD_DIR]          # applies manifest/ then kld/, builds
    CMAKE_ARGS=-DRAD_WITH_HIP=OFF NO_BUILD= tools/radiance-quantdev/build.sh ...   # host backend only (what the tests below used)

`build.sh` refuses a checkout that is not at `9daa52a9` (or already at the patched tree), applies the series with
`git am --3way` on a branch `quantdev-2.6.0`, compares the resulting tree with the one the series were exported from, then runs
`cmake -G Ninja` and `ninja`. Environment: `CMAKE_ARGS`, `JOBS`, `NO_BUILD=1` (apply and verify only).

By hand: `git checkout -b quantdev 9daa52a9 && git am --3way tools/radiance-quantdev/manifest/0*.patch tools/radiance-quantdev/kld/0*.patch`.

## Reproducing (the check)

`git am` of both series on `9daa52a9` gives the tree `cf154c17...`, the tree of `wip/w312-kld`, **commit by commit** (all 18 trees equal;
the commit hashes differ because `git am` writes the applier as committer). The `kld/` series also applies on stock alone (no `manifest/`)
and gives `wip/w312-kld-stock`'s tree `f0e1cf51...`. Done on the VM and on box2 (`build.sh`).

## What changed underneath, 2.3.0 -> 2.6.0

- **`plugin/exl3import` left the tree (2.4.0)**: `core/format/final_trunk.cpp` and the manifest's `act` lines include its headers
  (`exl3i_encoding.h`, `exl3_act.h`). Patch `manifest/0001` copies the four headers back, verbatim from 2.3.0, at their old paths
  (headers only, no CMake). This keeps the manifest's `final` lines writing the **`exl3i`** scheme / quantiser name; keptn's
  runtime accepts it as the legacy alias until r0.9.0, its canonical name is `ktqi` (`ktqi_encoding.h`, same planes).
- **`core/config.cpp`** went from a flag table + `if (S("--x"))` chain to one `opt_*` table that parses, prints help and shows
  the value. The `--kld-progress`, `--kld-serve`, `--kld-serve-rows` options are ported to it; the cross-checks stayed in
  `config_parse`.
- **`docs/`** was cut hard (GUIDE.md lost its key tables, TOOLS.md shrank). The patches' GUIDE.md edits are dropped; the TOOLS.md
  text is a bullet each plus the "Recording references while serving" section at the end of `docs/TOOLS.md`.
- **Batch builder**: `BatchBuilder::build` fails through `fail(RAD_E_STATE, ...)` now, not `return nullptr` (`kld-serve`'s row cap).
- **Server**: `Server::submit_all` has a new 4th argument (`gone`, client left); `kld-serve`'s `jobs` is now the 5th.
- **Scheduler / engine / oai**: new neighbouring code (room gate before the prefix-cache restore, `save_prefix_cache` dep,
  `control_vector_names`); kept both sides.

## Patches

### `manifest/` (`pr/manifest-load`)

| patch | what |
|---|---|
| 0001 | the four `exl3import` headers `core/format` reads, back in the tree (new for 2.6.0) |
| 0002 | `RadFile::open` takes a **manifest**: a text file, first line `base PATH`, then radmix's mixfile lines (`<weight> <donor>`, `add`, `drop`, `act`). The image radmix would write is built in memory, each weight's bytes mapped from its donor file (no packing). `rad-info --image-dump` writes the image for the identity check |
| 0003 | `is_container` takes a manifest; the loader's direct (O_DIRECT) reads go through `RadFile::open_direct` / `read_direct`, one reader per donor; the mover's file tier refuses a manifest |
| 0004 | `<weight> final DIR codebook=CB [rate=K]` lines: an exl3i trunk weight served from a quantiser's `final/` directory with no pack (`core/format/final_trunk.*`) |
| 0005 | `engine_bringup`: the direct reader's lock is declared before the fill that takes it (build fix of 0004's port) |
| 0006 | `main`: the soft fd limit raised to the hard one (cap 65536): a manifest over ~600 donors opens one descriptor per donor |
| 0007 | `rad-info --weights-dump OUT [--only NAMES]`: every entry's identity (name, quantizer, options with `src=` masked, encoding, shape, layer / expert / slot, plane bytes) |
| 0008 | `final_trunk`: `config.json` / `stamp.json` read through `rad::Json` (2.2.0's `util/json.h`) |
| 0009 | `final_trunk`: mad is the one exl3i codebook (the stamp's `mad` or `hash`) |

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

## Tests (box2, 2026-12-07, host backend `-DRAD_WITH_HIP=OFF`, patched tree vs plain `9daa52a9`)

Raw logs: `data/w312-quantdev/`. Plain 2.6.0 was built the same way beside it.

| | patched | plain 2.6.0 |
|---|---|---|
| `build.sh` (apply, tree check, build) | builds; one target fails to link: `tests/device_test` (`rad::aql::chains` undefined, host-only build) | same failure |
| `kld_test`, `kld_serve_test`, `config_test`, `format_test` (manifest, `final/` lines) | pass | (`kld_*` are the series' own) `config_test`, `format_test` pass |
| `engine_e2e_test`, run from the build dir | **74 cases, 1987 checks, 0 failures**, including the 4 `kld_serve_*` cases | 70 cases, 1788 checks, 0 failures |
| `ctest -LE 'gpu\|oot'` | 229 tests: 217 pass, 12 not passing (list below) | not run whole; the 10 patched failures other than `device_test` / `engine_e2e_test` re-run: the same 9 fail, `rad_export_test` passes |

Not passing, identical on plain 2.6.0 where re-run (nothing the series touches): `device_test` (not built), `images_test`, `quant_test` ("two plugins
claim the name 'libquant'"), `recipe_test`, `text_test` (needs `RAD_TEST_GGUF*` files), `videos_test`, and the four
`kbench_model_qwen3.8-next-flash-*` fixtures (`avx_hc_read` tolerance). Two artefacts of running on box2 are not failures: `rad_export_test`
aborts when `HIP_VISIBLE_DEVICES=-1` is set (passes without it, on both trees), and `engine_e2e_test` under `ctest` fails
52 cases because it finds `data/recipes` through a compile-time relative `__FILE__` that breaks with a build dir in `/dev/shm`
(run it from the build dir instead). `kld_serve_scoring_passes_survive_preemption` failed once on a box at load ~30
("preempted 0 times": the test's own comment says a loaded host may never overlap the four sequences) and passed on the quiet re-run.

    ctest --test-dir BUILD -R 'kld_test|kld_serve_test|config_test|format_test'
    (cd BUILD && tests/engine_e2e_test)          # RAD_TEST_FILTER=name for one case
    ctest --test-dir BUILD -LE 'gpu|oot'         # every suite that needs no card (~30 min on box2, the kbench fixtures dominate)

Not run: a HIP build and the GPU tests (the cards were w310b's). The `kld-serve` device path (pinned-row copy behind the model
pass, the head sized for `--kld-serve-rows` extra rows) and the manifest's direct reads on a real card are therefore untested on 2.6.0;
`DESIGN-kld-serve.md` lists what needs a card.
