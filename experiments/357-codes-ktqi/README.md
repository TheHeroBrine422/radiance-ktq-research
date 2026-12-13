# 357 — candidate codes in keptn's ktqi decode-band kernels (w366)

Prototype: mad L16 (shipped) vs mad with 24-bit states (L24) vs two V = 2 codes from #355 (LUT `999726708`, two-word) as rate
policies inside keptn's `radiance-ktq` kernels (byte-sum GEMV, nt_pass decode form, wdec8). Report:
`rad-local/workers/out/w366.md` (headline, tables, checks). Code: keptn worktree `forks/radiance-ktq-w366`, branch
`wip/w366-codes` (local only), also as `patches/` here (`git am` onto keptn main `a1c28b0`).

## Files
- `patches/000[1-4]-*.patch` — the branch: `plugins/ktqi/ktqi_codes366.hip.h` (policies + oracle), `ktqi_mad.hip.h` (the GEMV's
  V = 2 branch; mad code objects byte-identical), `tests/bench_codes366.hip` (+ `tests/prog355.h`, CMake target).
- `agg366.py` — jsonl → full per-point table; `summ366.py` — headline ratios (geomean over shapes) and 27B trunk sums per step.
- `loops.sh` (GEMV hot loop via radiance `libr4d/isa` dis.sh / loop.sh), `ntloop.py` (nt_pass main loop: the backward branch
  with the most WMMA) — instruction classes per code.
- `../../data/w366/` — `times1.jsonl` (codes blocked, 3 passes), `times2.jsonl` (interleaved, 5 passes: gate_up / down / qkv /
  moe1536), `times3.jsonl` (interleaved: gdn_qkv / gdn_z / attn_qg / attn_k / attn_o), check logs, negative controls, GPU
  ctests, plugin-path cross-check (`xcheck.log`, bench_twopass a8q vs f16), res.sh / waterfall / loop counts.

## Rerun (dad1, RX 9070 XT; never the iGPU)
```
# SDK: radiance v2.9.0 built + installed to /data/w366/sdk290 (sdkbuild.sh); LUT tables: data/w359-run2/LUT/999726708.K*.L16.lut
cmake -S <keptn worktree> -B build-k -G Ninja -DCMAKE_PREFIX_PATH=/data/w366/sdk290 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 [-DKTQ_BUILD_<other plugins>=OFF]
cmake --build build-k --target bench_codes366          # ~4 min (1301 kernel instantiations)
flock /root/card0.lock env HIP_VISIBLE_DEVICES=0 build-k/plugins/ktqi/bench_codes366 --check 1 --time 1 \
  --codes mad,l24,lut,w2 --K 2,2.5,3,4 --paths gemv,nt,wdec8 --T 1,2,4,8,16 --shapes gate_up,down,qkv,moe1536 \
  --reps 100 --passes 5 --lut <dir of the .lut files> --out times.jsonl
W366_NEG=L ... --codes l24 --time 0     # negative control: must FAIL
python3 summ366.py times2.jsonl times3.jsonl --shapes gate_up,down,gdn_qkv,gdn_z,attn_qg,attn_k,attn_o --layer
```
