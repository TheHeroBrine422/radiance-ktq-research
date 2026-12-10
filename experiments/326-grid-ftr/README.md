# 326-grid-ftr — sliding-grid free-then-requant pass (w326, INDEX #312)

Brief `rad-local/workers/instr3/w326.md`, report `rad-local/workers/out/w326.md`. The first multi-round free-then-requant (FTR) pass over the whole model, run on one box2 card.
Base: the shipped KTQ-V1 2.50 (`/data/q27/w214/lv/2.50`). Code base: w323 (`experiments/323-break-queue`: qad323 trainer, requant323, fam323, robust_paired).

| file | what |
|---|---|
| `mkschedule326.py` → `schedule.json` | the 16 rounds, fixed once (do not regenerate mid-pass). Round k, offset n from 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15: down_proj at n + 16 i, plus 4 mixer writers near (n + 8 + 16 i) mod 64 (1 o_proj + 3 GDN out_proj). An ILP picks each round's attention slot: every layer's writer is trained exactly once over the 16 rounds, every shift is ≤ 2, one o_proj per round (lead 12-10, option A: the strict rotation i = r mod 4 is infeasible together with coverage + shift ≤ 2) |
| `qad326.py` | qad323 + `--free-offload adam`: the freed tensors' Adam state + an fp32 master copy live in pinned host memory (host Adam step after the trainer's clipped gradient; same math). Lets 8 freed tensors (~482 M weights) fit on a 32 GB card |
| `grid326.py` | the restartable round driver: per round T (joint training of the 8 tensors on the current level) → R (requant323 of each at its shipped K, swapped in turn) → E (read F-CX A / F-XC A) → A (HL + 90 % bootstrap CI + tail guard vs shipped and vs the previous round) → CLN. Stop rule: two consecutive rounds each < 0.3 % marginal gain on both pools |
| `sync326.sh` | push the code to box2 `/data/q27/w326/code` |
| `qedit326.sh` | edit w323's queue.txt on box2 (`top TAG LINE` / `del TAG`) under `flock /data/q27/w323/queue.edit.lock` (lead 12-10: shared with w327) |

Tail watch (lead 12-10, w331): each round also logs the ratio vs shipped of cx-0033 / 0037 / 0046 / 0049 (`--tail-docs`) and their geometric mean, the > 1.5x / > 2x counts,
and F-XC A's 5 worst docs. A geometric mean > `--tail-pause` (3) writes `PASS/STOP` after the round: the pass pauses for the lead.

Memory (8 tensors, round 1, V 12): qad323's layout OOMs at the first backward. `--free-offload host` peaks at 28.7 GiB, ~40 s / step at full depth (round 1 frees layer 0).

## Box2 layout
`/data/q27/w326/<pass>/`: `rNN/train/` (trainer OUT: `train.jsonl`, `stdout.log`, `ckpt-2e+06/scales/` = the trained scales, kept for a later check; `state.pt` / `params.pt` deleted after the round),
`rNN/rq-<tag>/` (requant work dir: `result.json`, `ckpt/t.safetensors` = the trained bf16 tensor), `rNN/lv<i>/trunk`, `rNN/lv/trunk` (the level after the round = next round's input; symlinks + the rewritten layer files),
`reads/rNN/eval-{cxA,xcA}.json`, `rounds.jsonl` / `rounds.log` (one line per round), `driver.log`, `STOP` (yours), `STOPPED` (the stop rule).

## Run / resume / stop
- The pass runs as ONE job of w323's scheduler (top of `/data/q27/w323/queue.txt`, `@slot=train`, so w323 sees one trainer slot taken):
  `G326-pass1	@slot=train @mem=40 $PY /data/q27/w326/code/experiments/326-grid-ftr/grid326.py run --pass pass1 --rounds 1-8 --card $CARD`
- Resume: rerun the same command (or remove `queue/G326-pass1.fail` and let the scheduler retry): finished rounds / steps are skipped by their outputs; training resumes from `state.pt`.
- Stop: `touch /data/q27/w326/pass1/STOP` (exits at the next step boundary: after the current training / requant / read finishes; training checkpoints every 40 steps, so killing
  the qad326 PID is also safe — the scheduler retries twice, so touch STOP first).
- Rounds 9–16: add a job `--rounds 9-16` with the same `--pass` (round k's input is round k−1's level in the same pass dir).
- Other sizes: `--size 4.00` (head / R16 / ab / map214 K of that size; base read `w323/reads/base4.00`) with a new `--pass` name.
- Table: `grid326.py table --pass pass1` (markdown).
- Smoke / probes: `--tags T1,T2 --rows 2e4 --docs 20 --check-base --keep-params` (one custom round; the base read through this path is compared per document with w323's base read);
  `--max-steps 3` = a memory probe (training only).
