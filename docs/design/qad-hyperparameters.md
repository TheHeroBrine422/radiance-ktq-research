# QAD hyperparameters — the full list (12-06)

Every QAD / free-then-requant experiment states its value for each item below (or "default = …"), and a comparison between arms changes one
item at a time unless it is a deliberate joint grid. Known results are cited; "untested" means no logged experiment.

## Optimisation
| # | hyperparameter | what we know |
|---|---|---|
| 1 | **learning rate, per parameter group** (scales; freed dense weights; codes / anything else trained) | the dominant knob. V3.1 scales ladder 2.0 5e-4 · 2.5 2.5e-4 · 3.0 1.2e-4 · 3.5 6e-5 · 4.0 3e-5 (falls ~2× per 0.5 bpw); usable lr capped by blow-up documents (heal lens); 0.8B free tensor best ~3e-5…6e-5 effective weight lr (#260 / w265b). 27B free-tensor lr: only a 3-value screen on one tensor (w298) |
| 2 | **schedule**: warmup length, shape (WSD vs cosine vs constant), decay length / final-lr ratio | V3.1 uses warmup + cosine (QAD RULES); WSD untested on the 27B |
| 3 | **batch size** (rows or sequences per optimizer step) | 4× batch was worse at equal rows (#200, #220); no lr × batch rule yet → joint grid planned (v4.md) |
| 4 | **micro-batch / gradient accumulation** | mathematically equal at equal batch unless a per-micro-batch op exists (per-doc clipping, normalisation, numerics); only memory / speed otherwise |
| 5 | **total rows / steps** (and rows per trained parameter) | gain ∝ rows^0.4–0.6, no plateau at 14.5M (heal lens); raw mean is > 1 until ~2M rows at 2.5 while the typical doc already improves (heal.md:122) → short runs can look negative on the mean |
| 6 | **gradient clipping**: global norm value; **per-document clipping / loss capping** | `--clip-gnorm 3` used in w298; per-doc clipping untested (candidate fix for blow-up docs) |
| 7 | **regularisation / trust region**: weight decay, L2 or KL to the start point, do-no-harm projection on a sentinel panel (HV-B5) | untested; the lever the blow-ups point at |
| 8 | **AdamW β1 / β2 / ε** | found to matter little alone; may interact with lr / batch |
| 9 | **precision**: master weights / optimizer state dtype, bf16 vs fp32 compute | V3.1 setup; not varied |
| 10 | **EMA / checkpoint averaging; snapshot selection** (early stop on which slice) | early stop over snapshots used in w298 (monitor slice was selection-biased vs the judge) |

## What is trained and how
| # | hyperparameter | what we know |
|---|---|---|
| 11 | **which parameters**: scales only, scales + freed dense tensors, which tensor families / layers, how many at once | MLP-down first (#260); +gate inconclusive (w288) |
| 12 | **free-then-requant cadence**: free-train steps / rows per tensor, chunk size (t128 / t256), order of tensors, requant settings (H_in vs student Hessian), heal steps after requant | 0.8B: t128 ≈ t256; heals never improved anything (w288); 27B: ~70 steps / tensor only (w298) |
| 13 | **activation path during training**: A8 / int8 vs decode path | E1 (decode-path read of V3 vs V3.1) is open |

## Data and loss
| # | hyperparameter | what we know |
|---|---|---|
| 14 | **data mixture**: sources, chat vs plain, private traces share, document length / sequence length / window | JX31 blow-ups are short chats (w289 E3) |
| 15 | **masking**: gen-mask (assistant turns only for chat / agent docs) | AGENTS.md KL rule; must match the judge |
| 16 | **loss**: KL direction, temperature, full vocab vs top-k, token / document weighting | V3.1: forward KL to the bf16 teacher |
| 17 | **teacher**: bf16 same model vs a larger / better model, teacher-trace data | teacher-trace gain 6.7 % (session-overlap caveat unquantified) |
| 18 | **seed / data order** | seed spread ≫ doc CI on 0.8B (w288: 3.4 pts) → two seeds for any adoption |

## Reads
Every run logs **judge reads during training** (a cheap fixed pool every N rows: typical-doc HL, mean, blow-up count), not only at the end, so
the curve shows whether an arm is still improving, flat or diverging (user 12-06).

## Transferring from the 0.8B
Map HPs in **normalised units** (effective weight lr = lr × param RMS ratio; rows per trained parameter; steps per tensor), take 3–4 points on
the 27B, and fit the 27B curve's shift against the 0.8B map rather than copying values. Adam's best lr for matrices typically shrinks with
width (μP-like ∝ 1 / width), so a 27B optimum several × below the 0.8B's is expected; the 0.8B → 27B effect shrink is ~0.26 (w279).
