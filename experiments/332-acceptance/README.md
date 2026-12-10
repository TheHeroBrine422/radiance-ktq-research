# 332 — drafter acceptance read for a KTQ container (w332, INDEX #318)

One command measures how well the drafter that ships inside a KTQ 27B container predicts that container's own trunk, on a fixed public prompt mix.

## What it measures
- radiance serves the container with its own DFlash2 drafter (speculation on at the container's operating point: depth 7), one request at a time (c1),
  greedy (primary) or the model card's official sampler (secondary), 180 prompts = 6 categories x 30.
- Per request the numbers are the server's own: `/metrics` deltas (`radiance:engine_steps_decode_total`, `..._decode_tokens_total`, `..._draft_tokens_total`,
  `..._draft_accepted_total`, `..._engine_step_seconds_decode_total`) and the response's `timings.draft_n / draft_n_accepted / predicted_n`.
  **Acceptance length (AL) = decode tokens per decode (verify) step** (1 + accepted drafts per step; max 8 at depth 7); acceptance rate = accepted / drafted.
  Both sources agree (checked on every request: `m_draft == draft_n`, `m_accepted == draft_n_accepted`).
- Prompt mix (`tools/mkprompts332.py` -> `data/prompts332.jsonl`, `data/prompts332.manifest.json` with the pinned dataset revisions; seed 332):
  code = HumanEval stubs, math = MATH-500, chat = MT-Bench first turns, agentic = BFCL v3 live_multiple (request + function schemas through the OpenAI `tools` field),
  prose = Wikipedia article openings to continue, multilingual = Aya human-annotated (Arabic, Turkish, Chinese, Portuguese, Telugu, Yoruba x 5).

## Rerun for a new container (dad1, card 0)
```
/data/w332/code/tools/run332.sh /path/to/container.rad TAG greedy          # ~8 min: 180 prompts, results in /data/w332/res/TAG/
python3 -I /data/w332/code/tools/sum332.py /data/w332/res TAG [TAG2 ...] --ref v1-250-greedy-r1     # per-category table, paired ratio vs a reference
```
`run332.sh FILE TAG [greedy|off|default] [--max-tokens N]`; takes `/root/card0.lock`; box2: `CARD=n LOCK=/data/q27/locks/cardN.lock RES=... SDK=... HOME_DIR=... run332.sh ...`.
Profiles: `greedy` T=0 thinking off (primary, deterministic); `off` official non-thinking sampler (T 0.7, top-p 0.8, top-k 20, presence 1.5);
`default` official default = thinking on (xhigh), T 1.0, top-p 0.95, top-k 20; per-prompt seeds fixed (332 + 17 x index) in every arm.

## Prerequisites on the host (built once)
- stock radiance v2.7.0 for gfx1201 (box2: `/hero/q27/w322/sdk270`, copied to dad1 `/data/w332/sdk270`);
- keptn `ktq-2.7.0-r0.6.3` (bf10375) oot home, built with `install.sh --skip-tests --prefix <sdk> --home <home> --gpu-targets gfx1201` (box2 `/data/q27/w332/home-r063`, copied to dad1; the stock-plugin symlinks re-pointed to the dad1 SDK).
