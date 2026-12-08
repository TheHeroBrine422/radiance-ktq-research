# PREREG — w316 free-then-requant (FTR) family screen on Qwen3.8-27B (written 2026-12-08 ~3:50 AM CT, before any read of the fresh pools)

Brief `rad-local/workers/instr3/w316.md`; background `rad-local/notes/free-then-requant-handoff-2026-12-07.md`, w306 report. Nothing here is an adoption claim.

## 1. Arms (one tensor per family x two depths of the shipped 2.50 mix; `fam316.py list`)
Free the arm's tensor(s) (fp32 master from the ORIGINAL bf16 weight, no scales), every other tensor at its shipped codes and scales (frozen), train 2.0 M gen rows with w306's recipe
(Adam beta 0.9 / 0.99, **absolute peak weight lr 1e-4 for every family** (lr / sigma differs per tensor; logged), warmup 8 steps + cosine to 0, clip-gnorm 3, **--clip-doc 3**, V 12 x Q 1024, seed 1000,
w214 plan = qad + fit pools, never verify, never the fresh pools; the same data in the same order for every arm), re-encode with the production quantizer at the tensor's shipped K
(`rxq quant`, v3.toml, H_in = calib Hessians of the bf16 model, H_out bn1920), fold the release's post passes (writers: C9; gate / up: swj re-run on the re-encode), swap into the shipped level.
| family | tensors (L = early-mid / late) | post pass after the re-encode |
|---|---|---|
| full-attention q / k / v / o | self_attn.{q,k,v,o}_proj at **L11 / L43** (full attention is l % 4 == 3; L12 / L44 are GDN) | o: C9 (alpha -1) |
| GDN in_proj (qkv) / out_proj | linear_attn.in_proj_qkv, linear_attn.out_proj at **L12 / L44** | out_proj: C9 (alpha 3) |
| MLP down | mlp.down_proj at L12 / L44 (**L44 = w306's existing 2.0 M-row lr 1e-4 arm, re-encoded then; trained WITHOUT --clip-doc, not retrained**) | none (alpha 0) |
| MLP gate / MLP up | mlp.gate_proj and mlp.up_proj at L12 / L44, **one tensor per arm** (two families) | swj re-run on the arm's tensor + its pair partner (plain re-encode of the partner's original weight = the shipped codes) through the SwiGLU (rxq.swjfit, release settings, one pass for the four arms) |
Interpretation flag: "gate / up" is read as TWO families (gate, up: one tensor each). A first version freed the gate + up pair together (one container weight, 178 M weights) and ran out of the 32 GB card at the
recipe's memory (peak 30.9 GiB, OOM at step 6: the trunk's int8 codes take ~25 GB); single tensors (89 M weights) fit as down44 did (29 GiB). The partner's svh in a gate / up arm differs from the shipped file by the swj refit
(joint fit: c_u is the closed form given c_g). in_proj_z is not screened ("others if cheap": not run).
18 arms = 17 trained + the reused down44. Tensors identical to the shipped file outside the arm's layer-file keys by construction (`requant316.py` rewrites only the arm's keys; checked: result.json).
Pipeline check (before the arms): a re-encode of the ORIGINAL weight of 7 tensors (o43 out44 qkv12 q11 v43 k43 down12) reproduces the shipped record / suh / svh byte for byte (`zero/`), the gate / up re-encode (L12) reproduces record and suh (svh differs by the swj: 7-8 % mean).

## 2. Reads
Judge pools: w314's fresh pools **F-CX half A (decides)** and **F-XC half A (confirms)**; **half B is never read**; F-OOD not used. In-trainer forward (a8-int8, compiled scales, as w298 / w306), KL on the scored gen rows
(the goldens' gen masks), per-document KL sums. Per arm: `base` = the shipped 2.50 level (read once per pool), `dense` = the trained state before the re-encode, `rq` = the re-encoded level.
No read of the fresh pools during or before training; the only in-training read is the calib fixed-eval (21 k rows, every 25 steps) as in w306. No arm is tuned on these pools (one fixed recipe).

## 3. Statistics and labels (fixed now)
Per arm and pool: paired per-document HL ratio of (rq / base) with a 90 % document bootstrap CI (2000 reps; `robust_paired.compare`), the ratio of means, the documents > 1.5x and > 2x worse, the tail guard
(`robust_paired.tail_guard`: excess mass > 0.5 %, > 1 doc above 2x, or > max(2, 1 % of docs) above 1.5x), HL(rq / dense) (the re-encode cost) and HL(dense / base).
Labels (AGENTS.md vocabulary; no magnitude bar, "any real gain counts"):
- **pass**: HL CI upper < 1 on BOTH pools and the tail guard not fired on either ("pass-but-guard" if it fired);
- **positive but unconfirmed**: HL point < 1 on both pools, CI upper < 1 on one of them (or on F-CX only);
- **inconclusive**: CI contains 1 on F-CX with the points on opposite sides, or one pool missing; **null**: both CIs contain 1 and both points within 0.5 % of 1;
- **negative**: CI lower > 1 on either pool. Ratio of means and the tail are reported next to the label; a label rests on the HL (typical document) + guard, as in #274.
Family ranking: by the F-CX A HL ratio (rq / base), confirmed by the F-XC A ranking (Spearman over the arms). Whether the gain tracks the sensitivity prices: Spearman (arms with 1 - HL on F-CX A vs w309's per-tensor probe
price m_dkl (K2.5 -> K2.0 swap, j217 slice `results/probes.tsv`, jc228 slice `probes-jc228slice.tsv`; gate + up summed) and w308 A2 / w309 `gprice` where available), reported as an exploratory rank correlation on <= 16 points
(no label from it).
KL-per-bit: every arm keeps the tensor's shipped K, so bits are unchanged (stated, not measured separately).

## 4. Known limits (written before the data)
One seed, one depth pair, one tensor per family, 2.0 M rows (keeps ~2/3 of the 10 M gain in w306), lr 1e-4 absolute for all families (not tuned per family: families with a smaller sigma are effectively
at a higher lr / sigma), single-tensor gains are small (w306: -1.4 ... -2.3 % typical document at the best lr for L44 down), so some arms will be inside the CIs; the fresh pools hold 150 / 152 documents a half
(CI width ~ +-1.5 % in w306's reads on 83 docs). The swj fit for gate / up is a re-run on a different card than the release's (w308: 94 % of channels identical to the shipped svh, the rest within 1.4 %), so the gate / up arms
also carry that scale noise (a zero-arm read is not run). The L44 down arm differs from the others by no --clip-doc. Teacher / fresh-pool documents with ledger status as in w314 (F-CX holds 115 verify_v31 documents:
never trained on).
