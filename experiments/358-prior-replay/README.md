# 358 — priors on the V3 search's proposed moves (w358, INDEX #346)

Offline replay, no GPU, no new reads. Rules: `PREREG.md` (committed before any recall number). Report `rad-local/workers/out/w358.md` (lead's copy), tables `data/w358/tables358.md`.

| file | what |
|---|---|
| `build358.py` | #183 driver `state.jsonl` + `assign/` → one row per proposed move (K of candidate and ref, the search's z / logr / pred_logr / decision, document-half outcomes) → `data/w358/moves358.npz` (3,662 moves) |
| `fit354.py` | w354's price / feature / ridge code, **unchanged copy** (features of a K change, `ridge`, `Feat`, `f2s_model`) |
| `replay358.py` | `feats` (45 fit354 features of every banded move) and `score` (the priors, leave-one-round-out refits, metrics, batch bootstrap, round-halves, controls) → `data/w358/results358.json` |
| `show358.py` | markdown tables from `results358.json` |

Inputs (copied from `exp/w354`, small): `data/w358/in/` — `prices-{2.50,3.00}.json`, `fit-{2.50,3.00}-pairs.npz` (history pairs), `maps/`, `f2s/`. The driver state is
`/workspace/rad-local/workers/lead-srch/run/drv` (VM; 5,388 submits / 33k lines, kept out of git: 150 MB with the assignments).

## Rerun
```
python3 -I build358.py /workspace/rad-local/workers/lead-srch/run/drv ../../data/w358/moves358.npz
python3 -I replay358.py feats --moves ../../data/w358/moves358.npz --in ../../data/w358/in --out ../../data/w358/feats358.npz
python3 replay358.py score --moves ../../data/w358/moves358.npz --feats ../../data/w358/feats358.npz --in ../../data/w358/in --out ../../data/w358/results358.json --boot 2000   # ~1 min, needs scipy (no -I)
python3 -I show358.py ../../data/w358/results358.json > ../../data/w358/tables358.md
```
