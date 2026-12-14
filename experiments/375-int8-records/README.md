# 375 — per-tensor stock int8 (i8a8h) records inside qwen35_ktq (INDEX #365, w375)

What it is: KTQ-V1 containers where chosen trunk tensors are radiance's own rotated int8 records (i8a8h:
`affine codes=i8 [1x1] scale=bf16 [1x128] transform=fwht128`, what libquant's `rtn` / `gptq codes=i8 group=128 scale=bf16
transform=fwht128` writes; IQ8R's u8-per-256 form is served too) beside the ktqi (mad) records, served per tensor by qwen35_ktq —
keptn's Option B (12-13): no container-format bump, libr4d's tuned int8 kernels (`gemm_nt_q` at i8a8h, `had_quant_act_i8g`).
Report: `rad-local/workers/out/w375.md`. Background: #360 / w369 (int8 with one scale per (row, 128 of K) is the real top trunk level).

## The rule the allocation side must keep (knapsack constraint)
A **shared-input group is int8 as a whole or not at all**: its members read one input, quantised once.
| group (one layer) | members | int8 choice |
|---|---|---|
| attention input | `attn_qg`, `attn_k`, `attn_v` | together |
| GDN input | `ssm_qkv`, `ssm_z`, and `ssm_ab` where the container fuses a / b | together |
| attention output | `attn_output` | alone |
| GDN output | `ssm_out` | alone |
| MLP input | `ffn_gate_up` (one stacked weight) | alone |
| MLP output | `ffn_down` | alone |
| head | `output.weight` | **not offered** (the plugin refuses an int8 head: it writes f32 logits, which `gemm_nt_q` does not) |
The MTP head runs the same attention / MLP blocks (its groups would follow the same rule; untested, no container has one); `mtp.fc`, the
MTP / DFlash1 draft heads refuse an int8 weight by name. The plugin refuses a mixed group by name; `int8rec375.py pack` refuses an
incomplete one.
Price per group = the members' int8 bytes (8 bits + 16 / 128 a weight for the bf16 scales) minus their ktqi bytes; the runtime adds one
`had_quant_act_i8g` launch per int8 group (it replaces the group's ktqi AQ plane, so no second quantisation).

## Runtime (keptn's radiance-ktq, branch `wip/w375-int8-records`, not pushed; patches in `patches-radiance-ktq/`)
- `common/ktq_arch/ktq_dense_op.h`: `KtqDenseWeight::is_i8` (stock views via `rad::arch::decl_w8h_views`, row / column shards, row
  parts, spans); `KtqI8In` (one per shared-input group: refuses a mixed group, declares the group's int8 pair and one
  `had_quant_act_i8g` over its bf16 input); `decl_ktq_proj` / `issue_ktq_proj(_rows)` serve an int8 weight by `gemm_nt_q` i8a8h over
  that pair; `ktq_act_same` leaves int8 groups to KtqI8In.
- qwen35_ktq blocks (attention, GDN, MLP, the pipelined MLP piece) issue each int8 group's pair after its producer. The geometry
  pre-pass fuses a layer whose `ssm_ab` is int8.
- Host test `tests/qwen35_ktq_test.cpp: test_int8_records` (TP1 / TP2, ssm_ab case, refusals).

## Converter `int8rec375.py`
`enc OUT rtn|gptq KEYS` (stock-form codes from the bf16 checkpoint: W F / 128 per (row, 128) on the unnormalised Hadamard F, bf16
scale, MSE-best clip of 0.50–1.00 × amax; `gptq` = GPTQ against F H F, natural order, damp 0.01, scales picked as GPTQ reaches each
group — upstream IQ8R's recipe), `pack` (records into a container), `splice` (the same entries dequantised to bf16: (codes · scale) F;
an int8 ssm_ab becomes the plain pair ssm_a / ssm_b), `check`, `transplant` / `extract` (copy stored entries between containers: the
mad side of a speed pair on a 16 GB card). Our own encoder's int8 (w369 `i8g128`: two-sided su / sv signs + output Hadamard + H_out
LDLQ + refit) is **not** expressible as stock records (the stock record has the input fwht128 only); shipping it needs an encoder run
in the stock basis.

## Rerun
- colo: `code/enc375.sh rtn` / `gptq` (env361 for gptq) → `/data/work/w375/enc-{rtn,gptq}/` (30 checkpoint linears of `sets375.txt`).
- dad1 (`/data/w375`, stock radiance 2.9.0 SDK `/data/w366/sdk290`, `scripts-dad1/`): `cfg.sh`, `bk.sh` (build), `mkhome.sh`, `q1.sh`
  (all-mad identity: this branch vs keptn main on the V1 2.50), `mk.sh` + `q2.sh` (t25 int8 vs splice on jc228, `ana375.py`),
  `mkspeed.sh` + `q3.sh` (`bench.sh`: w286's bench61.py rows, the 7.00 pick's groups as stored vs int8, inside the 2.50).
- box2 (w323 queue, `queue375.txt`, `run375.sh`): build against w371's 2.9.0 SDK, the shipped 7.00 with `s7ab` as int8 (GPTQ form),
  jc228 reads TP1 / TP2 + splice, `benchset` (TP1) / `benchset2` (TP2) speed rows, `ana`.
