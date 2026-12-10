# 331 — FTR / psp tail: which documents get worse, and a tail-safe objective (w331, INDEX #317)

CPU-only analysis of existing reads; no new GPU job. Report: `rad-local/workers/out/w331.md` (lead's copy).

## Inputs
- `raw/w331raw.json` — per-document `[kl_sum, scored rows, tokens]` of every half-A read of w316 + w323 on box2
  (`/data/q27/{w316,w323}/reads/*/eval-{cxA,xcA}.json`, 332 reads) + the half-A rows of the pools314 metadata. Half B is never indexed.
- `raw/feat331.json` (**not in git**: per-document features of the training mix, incl. agent traces) — `feat331.py` on box2
  (`/data/q27/w331/feat331.py`; ~20 s, nice 19).
- `rawjc/` (**not in git**): jc228 golden `kld.json gen.u8 rows.f32` (dad1 `/data/w299/golden-jc228`) and the per-row reads
  `base250` (dad1 `/data/w299/scores`), `w308-{C,S1,C0,B}` (dad1 `/data/w308/scores`), `w315-Cs1` (`rad-local/workers/w315/scores`).

## Rerun (from this folder)
```
python3 tail331.py raw/w331raw.json > out/tail331.md     # recurrence, features, recurring-bad table (also out/tail331.json)
python3 arms331.py > out/arms331.md                      # per arm harm on the 4 wildchat long chats
python3 layer331.py > out/layer331.md                    # single arms: harm vs layer
python3 guard331.py > out/guard331.md                    # #274 tail guard with / without the recurring docs; plain re-encodes
python3 comp331.py > out/comp331.md                      # training-mix composition (aggregate) vs the bad docs
python3 pos331.py rawjc > out/pos331.md                  # psp (jc228 rows): recurrence across psp seeds, where inside the docs
```
`robust_paired.py` = w323's copy (#274). Base of every ratio = shipped 2.50 (`w323/base2.50`, identical to `w316/base-base`).
