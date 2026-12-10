# 314 — quant-dev patch series on radiance 2.7.0, GPU tests on dad1 (w328)

The series (`tools/radiance-quantdev/{manifest,kld}/`, README there) rebased from 2.6.0 to **v2.7.0** (`d6be929d`, ABI 49), `ktqi` rename
(`manifest/0010`), built with HIP (gfx1201) on dad1 and tested on the RX 9070 XT. Report: `rad-local/workers/out/w328.md` (lead's copy);
numbers below.

## Layout
- `tools/` — the scripts that ran on dad1 (`/data/w328`): `build-radiance.sh` (cmake + ninja + install, tests ON), `mkhome.sh` (RADIANCE_HOME =
  keptn main's oot plugins from box2 w322's `home-b9` + stock plugin links into the patched SDK), `mkgolden20.py` (the first 20 documents of golden
  jc228 as a golden), `mkmanifests.py` (identity / mix manifests + radmix mixfile), `score328.sh` (one `--kld-ref` read), `ident328.py`
  (pairwise whole-model KL and row-by-row comparison), `serve328.sh` + `client328.py` (a server without / with `--kld-serve`; `--kld-record`).
- `data/scores/` — every read's report JSON (`.json`; the `.rows` files are 350 KB each, their sha256 are in `rows.sha256`), `ident-arms1.{json,out}`,
  the `--kld-progress` file of arm E; `data/man/` — the manifests; `data/serve/` — the server runs; `data/logs/` — startup logs of the reads, test logs.

## Results (dad1, RX 9070 XT 16 GB, Qwen3.8-27B EXL3-V3 2.00 bpw vram container, 20 documents of golden jc228 = 21 802 rows, 20 143 scored, bf16 KV)
Identity check only (the golden is a retired judge; no model decision rests on it).

| pair | whole-model KL | max row diff | `.rows` bytes |
|---|---|---|---|
| A container vs A2 container (run twice) | 0.12634967 = 0.12634967 | 0 | identical |
| A container vs B manifest (every weight from a byte copy of A) | 0.12634967 = 0.12634967 | 0 | identical |
| A container vs E container with `--kld-progress` | 0.12634967 = 0.12634967 | 0 | identical |
| **C manifest mix** (A + 84 weights of layers 0-15 from the 3.00 bpw container) vs **D radmix container** of the same mix | 0.11350183 = 0.11350183 | 0 | identical |
| (sanity) A vs C | 0.12634967 vs 0.11350183 | 5.7 | differ: the donor weights are really served |

`rad-info --image-dump` of the mix manifest equals the radmix container byte for byte (cmp); `--weights-dump` of the identity manifest equals the
container's and the mix manifest's equals the radmix container's (sha256 in `data/dumps-sha256.txt`). The progress file: 20 lines, rows / row0 equal
to the golden's, `kl_sum` within 4e-16 relative of the rows file, per-position KL in `.kl` equal to the rows file's column 0.

kld-serve on the card (6 text documents, 7 278 rows, 512-head): greedy requests with logprobs (3 requests, 72 tokens) **identical** with and without
`--kld-serve` but for `timings`. The recorded golden vs `--kld-record`'s: tokens equal; `--kld-ref` of the `--kld-record` golden scores 4e-11 (the run
is deterministic); `--kld-ref` of the serve-recorded golden scores mean KL **7.3e-6**, p99 2.1e-4, max 4.1e-3, top-1 100 %, ppl ratio 1.00004
(the design note expected ~1e-6; M-dependent GEMM rounding, not attributed further). Both goldens pass `scripts/kldgold.py validate`.

Tests (dad1 build with HIP, tests ON): `kld_test`, `kld_serve_test`, `config_test`, `format_test` (69 cases incl. the new `final` line test) pass;
`engine_e2e_test` 74 cases / 2207 checks / 0 failures (5 skipped: fixtures not present); full `ctest -LE 'gpu|oot'`: 261 tests, 253 pass, 7 skipped
(no device test files / fixtures), 1 failed = `engine_e2e_test`'s `kld_serve_scoring_passes_survive_preemption` (timing race; fixed, below).
