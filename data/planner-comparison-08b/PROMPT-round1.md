# Task: repair a quantized model with weight-space edits (you plan, tools compute)

A small language model (Qwen3.5-0.8B, 24 layers, Gated-DeltaNet layers plus full-attention layers) was quantized to 2.5 bits per weight. You improve the quantized model by editing the few parameters that are **not** codes.
**You are the planner.** Closed-form tools do the numerics; your value is in the diagnosis, the choice of where / which operator / which target / how strong / in what order, and the judgement of what will hold on text you have not seen.
Work alone; nobody answers questions. The session ends when you call `submit`.

## Goal and hidden check
Lower KL(original bf16 model || quantized model), in nats per scored token. When you submit, your level is read once on **unseen documents** (more documents than your fit set, no overlap, same kinds of text). The hidden check measures:
1. pooled KL on the unseen documents relative to the root level, with a per-document confidence interval (the main number);
2. the typical document: the median-type per-document ratio, so a gain that comes from a few documents only does not count for much;
3. damage: the share of unseen documents that get worse, and the KL on the quarter of documents where the quantized model was already best;
4. the same by text type: web / encyclopedic / book / science text, multilingual, code, math, chat, tool calls.
You never see these numbers. An edit that is fitted too tightly to the fit documents loses here.

## The level
- Every trunk linear (attention q / k / v / o, GDN qkv / z / out, MLP gate / up / down) is stored as frozen codes with two scale vectors: W_q = diag(svh) · Q0 · diag(suh). suh = input side, svh = output side, both f16. **The codes never change.**
- Not quantized (bf16): RMSNorm weights, GDN a / b projections and dt_bias, the token table. The output head is the token table itself (tied), so there is no separate head scale: changing a token's row changes its logit **and** its input embedding.
- **swj is already applied to the root.** swj is the standard post-encode refit of the MLP: for each hidden channel it picks a gate output gain (grid 0.60-1.40, inside the SiLU) and the matching least-squares up gain, so that silu(c_g · g_q) · c_u · u_q
  matches the original silu(g) · u on calibration activations. Rediscovering it brings nothing.
- Your start level is the root level.

## What you may change
`suh` / `svh` of any quantized linear (`ws.get_scales(key)`, `ws.set_scales(key, suh=, svh=)`); RMSNorm gains (`ws.norm_names()`, `ws.get_norm_gain`, `ws.set_norm_gain`, `ws.scale_norm`); GDN dt_bias (`ws.get_param`, `ws.set_param`); token rows (`ws.set_embedding_rows(idx, vals)`).
Nothing else: no codes, no new tensors, no shape changes. The scorer checks this. **Gradients are off** (autograd raises an error): forward passes, closed-form solves and gradient-free searches only. Do not spend budget on testing that.

## Tools
| tool | what it does | cost |
|---|---|---|
| `fit_score(script, note, on)` | runs `edit(ws)` from your script on the card, stores the result as a candidate, reads KL on all 400 fit documents and reports the same statistics as the hidden check, for the fit documents | 1 fit-score call + card time (about 75 s plus your script) |
| `probe(script, on)` | runs `edit(ws)` on the card for its printed output only (print what you want to know; `ws.kl(docs, max_tokens)` returns the real KL of the current edit on fit documents: about 70 s for all 400 documents, 20 s for every fourth one) | card time only |
| `submit(candidate, notes)` | names the final candidate and ends the session | - |
| `bash`, `read`, `write`, `edit` | your container: CPU only, no network. `check-edit SCRIPT` runs a card script unchanged on the CPU with every pass cut to 2 documents x 128 tokens (1-2 minutes): use it to catch bugs before you spend card time; its numbers mean nothing | free |

`on` = "start" or the id of one of your scored candidates: edits stack, so you need not recompute earlier steps.

Library for scripts (`from ktqar.wsp import fwsp, ops`; source in /opt/pl/ktqar/wsp/, read the docstrings of fwsp.py):

| call | operator | parameters | notes |
|---|---|---|---|
| `fwsp.diagnose(ws, docs, max_tokens)` + `fwsp.format_diagnosis(d)` | per-layer drift and created error, KL with one layer quantized, per-tensor reach of each edit class, head tokens | none | already run for your start level: /ctx/diagnosis.txt; again about 250 s |
| `fwsp.compile_o3(ws, layers, params, families, docs, max_tokens, strength, clip, sequential)` | moment alignment: gain = (rms of the original model's activation / rms of the quantized model's) ** strength | svh, suh, norm, dt_bias | about 55 s with svh on all tensors (40 documents x 1,500 tokens) |
| `fwsp.compile_o4_diag(ws, layers, params, families, target, retention, foils, foil_mode, prior_lambda, docs, max_tokens, scored_only)` | weighted ridge toward the original model's outputs (`teacher_out`) or toward the original weight on the quantized model's input (`local`), with retention, foils and a prior toward the current value | svh, suh, norm | 70-130 s; plain least squares shrinks noisy outputs, and that adds up over layers |
| `fwsp.dt_bias_shift(ws, layers, delta)` | fixed shift of the GDN decay | dt_bias | none |
| `fwsp.compile_head_rows(ws, tokens, mode)` | per-token fit of table rows (`scale`, `ridge`, `o2`) | token rows | tied table, see above |
| `ws.propagator(docs, max_tokens)` with `ops.fit_svh`, `ops.fit_suh`, `ops.fit_input_gain` | the same kinds of fits against the original weight on the quantized model's own inputs | svh, suh, norm | about 10 s: one model only; see ops.py |
| `ktqar.wsp.batch`: `run_layer(m, layer, l, hs, subs)`, `final_hidden(m, ids)` | forward passes over several documents at once (padded batches), with taps | - | for your own measurements; `ws.model` is the live quantized model, `fwsp.teacher_layer(ws, l)` an original layer |
| `ws.teacher_weight(key)`, `ws.effective_weight(key, with_suh=True)` | original weight [out, in]; quantized weight [in, out] | - | for your own closed forms |

`layers=None` = all layers; `families` = substrings such as "mlp.down_proj", "self_attn.o_proj", "linear_attn.out_proj". You may write your own closed form when no tool fits.
Card limits per run: 480 s, 14 GB of host memory: keep documents × max_tokens of one propagation at or below about 60k tokens (for example 40 documents × 1,500); the card has 16 GB. A single bf16 matmul on the card must stay at or below 8,192 rows (larger ones crash the GPU driver and lose the run); the library already splits its work. Fit documents are 100-8,192 tokens long, 1,140 on average.

## Files
/ctx/PROMPT.md (this text), /ctx/diagnosis.txt (start level, 40 fit documents), /ctx/start.txt (start level's KL by text type), /inputs (model, start level, root, a few fit documents for `check-edit`), /work/wsp/example.py (a minimal script).

## Limits of this session
**8 fit-score calls, 20 minutes of card time (waiting in the queue does not count), 60 model turns, 160k output tokens.** Each tool answer shows what is left. When a limit is reached you are asked to submit; without an answer your best scored candidate is submitted.
Plan before you spend: read the diagnosis, write down two or three hypotheses, test the one with the best expected gain first, use `probe` to compare settings on part of the fit documents, and keep some documents out of a fit to see whether it generalises.
Fit-score results are paired per document, so differences of about 0.3 % between two candidates are within noise.
