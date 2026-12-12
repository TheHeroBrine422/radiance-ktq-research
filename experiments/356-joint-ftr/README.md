# 356-joint-ftr — joint FTR (freed weights + all trunk scales) as the default: PLAN ONLY, UNTESTED, nothing run (w356, INDEX #344)

Brief `rad-local/workers/instr3/w356.md`; report `rad-local/workers/out/w356.md`. Stopped by the lead (12-12) before any code or GPU job. This file is
the ready-to-run plan. Branch `exp/w356` from `exp/w351` (trainer lineage qad343 → qad345 → qad347 → qad349 → qad351).

## Where the defect is (read from the code)
- Every FTR launcher builds `--train-tensors fam323.regex(tags)`: `run343.py` / `run345.py` / `run349.py` `train()` (ftr / ref mode) and
  `run351.py trainer_cmd()`. qad220 `apply_trainable` then freezes every `<key>:r|c` scale. The result is "trainable: 4 vectors / 241 M values
  (frozen: 714 vectors)" (w345 FVb run.log).
- The scales-trained path already exists only as an equivalence-check option (`--scales-lr X` → regex `(rx)|(:[rc]$)`, w343 port). In that path ONE
  schedule drives both groups: the weights' warmup 8 + cosine-all, with the scales at X.
- The heal set = all of `stu.P` with no `--train-tensors`: FIN25 (the V1.1 finals, qad191) and w345 HC log "trainable: 720 vectors". With sp4 freed, P =
  714 scale vectors (the freed tensors' own r / c are popped by qad323 `install_free`, folded into the dense master) + 4 masters = **718**.

## Fix (not written)
- `qad356.py` = qad351 plus a second lr schedule for the scale Adam groups.
  - Flags: `--scales-lr` (peak), `--scales-warmup` (default 8), `--scales-decay-frac` (default 0.2) = the finals' heal: FIN25 args lr 2.5e-4,
    warmup 8, linear WSD, last 20 % decay, beta2 0.99, trust 0.3.
  - Hook: wrap the Trainer's `self.opt.step` (in host mode it holds only the scale groups; the freed masters step in `HostFreeCards.opt`) so that the
    scale groups' lr = `qad220.group_lr(s, k0, last, fork_sc, scales_lr, scales_warmup, N)` right before each step.
    - `fork_sc` comes from the run's own `cum`, captured by wrapping `Q.make_lr`.
    - The freed weights keep the main schedule (`--lr` = `--free-eff-lr`, warmup + cosine-all).
  - Per-step log `lr356.jsonl` (step, lr_w, lr_s).
- `run356.py train` default = joint: no `--train-tensors` (all P trainable = the heal set + the masters) + `--scales-lr 2.5e-4`. `--weights-only`
  restores the old regex (old behaviour exactly).
- Clipping stays the FTR trainer's: clip-gnorm 3 + clip-doc 3 over the global norm (scales + masters). Host mode asserts clip-doc > 0, so this is a
  known difference from the finals heal, which ran with no clip. **Lead decision needed** if that is not wanted.
- **Re-encode after joint training** (`run356.py requant`):
  1. `rxq.swj.apply_level(start level, CKPT_DIR, S)` folds the trained scales of every non-freed tensor into a level (the V1.1 release arithmetic,
     f16(stored × exp(log multiplier))). The ckpt's `scales/` has no file for freed tensors (`write_ckpt` iterates `stu.qlin`, and they were popped),
     so their old scales pass through untouched.
  2. `requant323.py` with refit off (w309 `iii_norefit`) re-encodes each freed tensor from its trained master, with level-in = S.
  - **Freed tensors' own scales:** their old su / sv are discarded. The encoder's fresh suh / svh from the new encode are used, plus the C9 fold for
    writers (`o19` / `out36`). No trained multiplier applies to them: they had none during training.
  - Reads then need no `--init`.

## Checks (planned)
- **(a)** w343 port template, legacy mix, split 32, Q 1024, V 4, seed 1001, 4 steps:
  - reference: qad323 (finals loop), sp4 freed with `--free-eff-lr 0`, scales `--lr 2.5e-4 --decay-frac 0.2 --warmup 8`;
  - new: qad356 joint, `--lr 1e-4 --free-eff-lr 0 --scales-lr 2.5e-4`.
  - Pass: train KL bitwise / ≤ 1e-5 relative on a warm Triton cache. Run the reference twice: w343 found a first-run cold-cache effect.
- **(b)** run.log "trainable: 718 vectors".
- **(c)** peak_gib A / B of the joint arm vs the weights-only arm, plus a `--depth-test 131072 --max-steps 3` probe (the finals plan's xg ~129k trace).

## §2 quick check (one pair each; sp4 on shipped 2.50, legacy mix, 2M rows, seed 1000, window 8,192, `--streams-in-flight 8 --rotate --windows-per-step 1`, lr_w 1e-4)
- **J:** joint. **W:** `--weights-only`, same rows / seed. **WH:** W re-encoded + a 2M-row heal (finals recipe) = "weights-only + an equal-rows heal".
- Train-side chatmon (w351's 50 docs) and fixed eval at step 0 / every 0.5M rows.
- Reads F2-CX A / F2-XC A / LC-A (python path, bf16 KV, scored rows): ana343 HL + 90 % CI + abs-floor tails + the turn slope.
- Question: is J ≥ WH (J ≥ W expected)?
- Throughput from finals-corpus precedents (w345, pair, rows/s): heal HC 224, weights-only FVb 242. Joint is unmeasured (it backprops from layer 0).

## §3 equal-card-hour screen (⅓ scale)
- **Data:** w344's finals corpus via `mkplan345.py --V 2 --Q 8192 --heal-deep xg1`.
  - A: `--rounds 0 --heal-rows R_A`.
  - C: `--rounds 1 --round-rows R_CJ --heal-rows R_CH`, the same hash-ordered prefix as A.
  - Monitor docs `monitor344.json`; chatmon as w351.
  - Long path: split 32, `--attn-gqa`, cap 262,144, window 8k, state detached between 8k windows (label: "window 8k").
- **A:** shipped → heal, ~5M rows (~6.2 h on a pair at 224 rows/s ≈ 12.4 card-h).
- **C:** shipped → joint FTR on sp4 for ⅓ of A's card-h → fold + re-encode → heal for the rest. Row counts are set from the measured rows / card-h
  (re-encode card-minutes reported beside).
- **Checkpoint pick per stage:** snapshots every ~0.5M rows + the end. Among checkpoints with chatmon ratio ≤ 1.10 vs the stage's step 0, take the
  lowest fixed eval (w351's monitor-only rule).
- **Reads:** F2-CX A (decides), F2-XC A, LC-A, LD-A (w348's 4-card read path).
- **Pre-registered:** C wins iff F2-CX A HL(C / A) ≤ 0.98 with CI upper < 1, F2-XC A confirms (HL < 1), and LC-A is not worse beyond the null band.

## Cards
- w323 scheduler, one pair per trainer (`pair343.sh`), reads / re-encodes via `solo343.sh`.
- Queued after w354's encodes, ahead of w352 / w351.
- Rough total ≈ 37 card-h (quick check ~12, screen ~25).
