# 299 — psp (CV-C1) encoder on GPU + first whole-model KL read (w299, 12-05)

Report (lab-local, headline first): `rad-local/workers/out/w299.md`. Nothing adopted; nothing on main.

| dir | what |
|---|---|
| `psp/psp_kernel.cuh`, `psp_bind.cu`, `exl3psp.py` | the GPU per-survivor block-LDLQ trellis encoder (HIP / CUDA, torch cpp_extension). `HALF` = qtf2's half arithmetic (V = I == qtf2 bit for bit; pend kept as fp16), `FLOAT` = the CPU kernel's arithmetic (bit-exact vs w294's `bt_encode_psp_ord`) |
| `psp/psp_hook.py`, `psp_job.py`, `run_arm.py` | installs the encoder into exllamav3's `ldlq_2hess_blocks` (copy of the fork's function, only the tile-encoder call changed; V_b from a wrapped `block_ldl`), runs rxq's quant job per attention tensor |
| `gate/` | gates: `cpu_ref.py` (w294's CPU psp on random tiles / V), `real_cpu.py` (CPU psp on the arrays of a real quantizer call), `gate_gpu.py`, `compare.py`, `quality.py`, `speed.py`, `run_quality.sh`; `btlib.*`, `bt.cpp`, `cbgen.py` = w294's CPU encoder (copied) |
| `tools/splice_planes.py`, `rad214.py` | copy of a released container with the `record` / `suh` / `svh` planes of given weights replaced (C9 folded); `--compare` = bit comparison of a re-encode with the container |
| `tools/score_dad1.sh`, `chunks_arm.sh` | one radiance --kld-ref read on dad1; the 64-tensor encode in restartable chunks |
| `stage/` | input staging (attention weights + their calib Hessians + H_out from colo to dad1) |
| `miniext/` | minimal `exllamav3_ext` stand-in (pack_trellis / pack_signs only) so the quantizer package imports on dad1 without the 180-unit JIT build; `ext.py` of the dad1 copy gets a 6-line proxy for the missing attributes |
| `attn_K_2.50.tsv` | the 64 attention tensors of the V3 2.50 mix with their K (release.mix) |

dad1 layout (`/data/w299`): `env.sh`, `exl3/` (exllamav3-frac b0052f7c), `code/` (rad-exl3-mix tools), `in/{ckpt,hess,hout}`, `rad/` (HF host-emb 2.50), `golden-jc228`, `jobs/`, `scores/`.

## Rerun (dad1; `cd /data/w299 && . ./env.sh`)
1. Inputs: `stage/stream_inputs.sh` (attention: weights from `stage/extract_attn.py`, calib Hessians of `layers.N.input` / `self_attn.o_proj.input`, H_out bn from colo) and `stage/stream_ssm.sh`
   (linear-attention tensors, same layout under `in2/`); the shipped file = HF `Hero422/qwen3.8-27b-exl3-v3-rad` `host-emb/qwen3.8-27b-exl3-v3-2.50bpw.rad` (sha256 503cb344…); jc228 golden from
   box2 `queue/slices/golden-jc228` (`stage/stream_golden.sh`); public golden from the challenge repo, cut to documents ≤ 16k tokens by `tools/pick_small.py`.
2. Gates (any card): `gate/cpu_ref.py OUT K n seed` (VM, AVX-512: w294's CPU psp on random tiles) → `gate/gate_gpu.py IN OUT float` → `gate/compare.py IN OUT` (must print "tiles identical: n / n");
   real tiles: `PSP_DUMP=dir PSP_DUMP_N=4 python3 psp/run_arm.py psp OUT --tensors …` → `gate/real_cpu.py` → the same two; `gate/quality.py` (HALF kernel's loss vs the CPU's), `gate/speed.py`,
   `gate/bench_plain_vs_psp.py`. V = I identity: `python3 psp/run_arm.py vI jobs/vI --tensors …` then `python3 tools/splice_planes.py BASE.rad cmp.json jobs/vI --compare`.
3. Encodes: `tools/chunks_arm.sh psp jobs/psp` (and `off` for the plain re-encode; restartable chunks), `tools/chunks_ssm.sh psp jobs/psp-ssm in_proj_z out_proj in_proj_qkv`.
4. Arm container + proof: `python3 tools/splice_planes.py BASE.rad rads/psp-attn.rad jobs/psp`, `python3 -m rxq.pairs mixes BASE.rad rads/psp-attn.rad --arm <keys> --planes record,suh,svh`
   (`RXQ_CENSUS=code/tools/store/census.py`). Reads: `tools/score_dad1.sh NAME RAD [GOLDEN]`, `tools/splice_score.sh NAME JOBDIR[,..]`; analysis on the VM: `tools/kl_read.py GOLDEN BASE.rows ARM.rows… --json OUT`,
   `tools/proxy_table.py off/log.jsonl psp/log.jsonl`.
Deviations from the repo / fork: none in the fork (`exllamav3-frac` b0052f7c is used unmodified; the psp hook replaces `Q.ldlq_2hess_blocks` at run time and wraps `Q.block_ldl`); the dad1 copy of the fork's
`ext.py` has a 6-line proxy class so the minimal `miniext` base extension imports (the rxq code stamp does not hash `ext.py`).

## Results (summary; full report `rad-local/workers/out/w299.md`)
`results/kl/kl_table.md` (jc228 + public16k + pooled paired HL for the psp arms; docsums_*.json = per-document KL sums of every read), `results/proxy/all_families.md` (psp / plain proxy by family), `results/gates/` (byte comparison of the plain
re-encode with the shipped planes, V = I identity, `rxq.pairs mixes` proofs, kernel bench), `results/encode/` (job logs and psp encode times). Rows files of the reads: VM `rad-local/workers/w299/scores/`.
