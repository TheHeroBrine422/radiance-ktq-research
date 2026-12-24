# HEPH encoder agents (#489, w504): lean data of runs 1 and 2
ktqar's HEPH mode, nemochonk experts, 7 of 28 MoE layers. Numbers are a whole expert's part of the MoE output error, not KL.
- `finalists.md` final tables; `candidates.csv` every candidate (one row an item set; never compare across sets); `items.csv.gz` every scored item (err = raw error, compare with cand `root`).
- `items/` the lists: fit sets 1 to 3, held-out sets 1 and 2 (set 2 in use), `cross`, `lowk`. **Agents never saw held-out numbers: do not give this folder to them.**
- `patches/` four finalists against the root encoder (#479's `plus`). `finalists.py` is a copy from ktqar (branch `wip/w504-heph-mode`, tools/heph) and needs that repo and its database.
- Full patches, session logs, databases: `rad-local/ktqar-data` (local).
