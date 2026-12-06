# EXL3-V2: how the released containers were built, and the V2 pipeline

(Moved from the top-level README on 12-06. Written for the V2 era: radiance 1.13, one GPU box's layout.)

### How a released container is assembled

The released containers are on Hugging Face; this documents how they were built. Every V2 container is a weight-by-weight mix (`tools/mix/radmix.cpp`, reflinks: no copy) of a base container and donors:
- **base:** EXL3-V1's 4.00 container, `q38-27b-sc4.00-e4.rad` (= `qwen3.8-27b-exl3-4.00bpw.rad` in the
  [EXL3-V1 repo](https://huggingface.co/Hero422/qwen3.8-27b-exl3-turboderp-ladder)); tensors a mix does not name
  (3 of the 16 mixes keep its embedding) come from it;
- **`${RXM_MODELS}/q38-27b-*.rad`:** other EXL3-V1 containers (sc/plain = the repo's SC / `-plain` files; e3–e6 =
  3–6-bit embedding) and `q38-27b-bf16.rad` (`rad-convert` of the bf16 checkpoint, no recipe);
- **`${RXM_OURS}/ours-K<k>.rad`, `hd-K<k>.rad`:** our quants, made by step 1 below (not published: ~200 GB).

```
tools/mix/build.sh                       # builds tools/mix/radmix (and hproxy, headdec); needs RXM_RADIANCE and RXM_PLUGIN
export RXM_OURS=... RXM_MODELS=...
envsubst < releases/v2/mixes/qwen3.8-27b-exl3-v2-4.00bpw.mix > /tmp/4.00.mix
tools/mix/radmix out-4.00.rad $RXM_MODELS/q38-27b-sc4.00-e4.rad /tmp/4.00.mix
```

Byte-identical output needs the exact base container we used (our local `q38-27b-sc4.00-e4.rad`, 13,693,493,248
bytes; the EXL3-V1 4.00 file on the leaderboard is 13,679,634,145 bytes; we have not checked which tensors differ)
and our original `ours-K*` containers; re-quantizing them is not guaranteed to be bit-reproducible.

### Run the pipeline

Needs: AMD RDNA4 card(s) with ROCm; radiance 1.13.0 + the `qc-exl3-ladder` plugins
([PR #292](https://codeberg.org/StillDeadcode/radiance/pulls/292)) and a server build with the KLD recorder
(`tools/eval/radiance-patches/`); exllamav3 1.6.3 in a torch-ROCm venv with `tools/quantize/exllamav3-quantize-head-memory.patch`
(`tools/quantize/exllamav3-environment.txt`); the challenge dataset `StillDeadcode/qwen3.8-27b-quant-challenge` (calib
Hessians, corpus, bf16 golden); the bf16 checkpoint `Qwen/Qwen3.8-27B`.

1. **Quantize** every linear at K1–8: `tools/quantize/ourq.py -K k -o OUT` (resumable per layer), container with
   `tools/quantize/ourconv.sh` (both driven by `tools/quantize/ourchain2.sh`). Heads: `--only-head`. ~40–80 min per K per card.
2. **Proxy table:** `tools/mix/build.sh`, then `tools/mix/hproxy CKPT HESS out.jsonl tag=container.rad ...`.
3. **Slices:** pools in `corpora/pools/pools.json`; `corpora/pickers/calib_slice.py` picks documents of a pool,
   `corpora/pickers/golden_pick.py` cuts the matching golden and corpus.
4. **Evaluate a mix:** `tools/mix/radmix` + `tools/eval/gold2.sh` (KLD + top-1 + per-row scores), or the queue workers
   `tools/search/auto/evalq2.sh`.
5. **Fit + solve:** `tools/search/kfit2.py KNAPDIR TARGETS` (env `KFIT_*`, see its header) writes the mixes and a report.
6. **Stream:** `tools/search/auto/auto.sh` with `state/stream` (fit → queue → evaluate, unattended); final:
   `tools/search/auto/finalsel.py` (candidates on the held-out slice) + `tools/search/auto/vpick.py` (paired-bootstrap picks).

The scripts were written for one GPU box and still assume its layout (next section); expect to adapt paths.

### Paths

Machine paths are environment variables. The defaults are the layout of the GPU box everything ran on, so nothing
needs setting there.

| variable | default | what |
|---|---|---|
| `RXM_WORK` | `/root` | work dir on the GPU box: `auto/`, `knap/`, `evq/`, `golden-*/`, `corpus/`, `challenge/`, card locks |
| `RXM_MODELS` | `$RXM_WORK/models/final` | EXL3-V1 containers (`q38-27b-<tag>.rad`) and their recipes (`<tag>.recipe`, as in `releases/v1/results/*.recipe`) |
| `RXM_OURS` | `/data/ours` | our K1–8 containers (`ours-K<k>.rad`, `hd-K<k>.rad`) |
| `RXM_MIX` | `/data/mix` | scratch for mixed containers (`radmix` output) |
| `RXM_RADIANCE` | `$RXM_WORK/install-card` | radiance install (`bin/rad-convert`, `share/radiance`) |
| `RXM_PLUGIN` | `$RXM_WORK/radiance-hero/plugin/exl3import` | the exl3import plugin of the qc-exl3-ladder plugins (EXL3 host decoder for `tools/mix/build.sh`) |
| `RXM_KLDBIN0` | `$RXM_WORK/radiance-kldgold` | the KLD-recorder build used by `tools/eval/gold2.sh` when `BIN` is not set |
| `RXM_KLDBIN` | `$RXM_WORK/radiance-kldgold-fast` | radiance server built with the KLD recorder (`tools/eval/radiance-patches/`) |
| `RXM_CKPT` | `/data/workspace/models/qwen38-27b-bf16` | bf16 checkpoint |
| `RXM_CONVDIR` | `/workspace` | rad-convert's working dir (reads `models/qwen38-27b-bf16` from it) |
| `RXM_VENV` | `/data/venv-exl3` | Python venv with torch (ROCm) + exllamav3 |
| `RXM_TEMPLATE` | turboderp's SC 4.00 `config.json` | template config for our exports |
| `RXM_LOGS` | `/workspace/logs` | logs of the CPU sweeps (`tools/e3`) |

Scripts also expect the GPU box's flat layout under `$RXM_WORK`: `hproxy/` (= `tools/mix/`), `ourq/` (= `quantize/`),
`knap/` (`tools/search/kfit2.py` + its data), `auto/` (= `tools/search/auto/`), `gold2.sh`, `golden_pick.py`, `aggscore.py`.
`releases/v1/` keeps its original absolute paths: it is the record of what ran.

Names: EXL3-V1 = the turboderp port; EXL3-V2 = mixed-K EXL3 on the f16-activation kernel; KTQ-V1 (formerly EXL3-V3) = integer compute; KTQ-V2 (formerly EXL3-V4) = the planned next format.

