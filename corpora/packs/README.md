# Document packs (INDEX #491): how to use
1. Pick by role in `registry.json`: judge tool calls on `own-tools-judge1` + `own-agent-judge1` / `judge2`; fit on `*-fit*`; `glaive-*` / `hermes-*` are second choice, `when2call` (foreign) never in a verdict.
2. A pack with `gold_dir` has bf16 references: read that golden with `--eval-sets NAME=<gold_dir>@DOCS.json`, DOCS.json = `[d["i"] for d in packs.pack(NAME)]` (packs without it have no reference yet).
3. Score with `<gold_dir>/gen.u8.model` (model-written tokens only), never `gen.u8`; report the first decision (call or answer) apart.
4. After a read call `packs.note_use(NAME, who, purpose)` (first read writes the ledger lines); own-* packs are invalid for levels trained on w230's data (V1.1, FTR).
5. Text: `packs.pack(NAME, text_dir, tokenizer=tk)` (xcorp-v1 dir, or w230's `teach230` dir for own-*); tests: `test_packs.py`, `test_template_mask.py`.

**nemochonk (INDEX #494):** `nemo-tools-fit1` (50, fit) / `judge1` (50) / `judge2` (31): turns written by nemochonk, one golden `box2:/hero/q27/w510/golden` (`gen.u8.model`: every row scored; `d["i"]` = document index). Nemochonk only, never for the 27B.
Read with `experiments/494-nemo-tool-packs/read510.sh RAD OUT.json` (2 cards, under labq), then `floor510.py /hero/q27/w510 BASE.json.rows ARM.json.rows`; decide on judge1 + judge2. The noise floor is two weight perturbations (`pert510.sh`), not another chunk size.
