# 398 swj rows: swj on activations from radiance's own calibration tap (w409)

Question: does swj fitted on real MLP-input rows from our `pr/calib-rows` radiance (`RADIANCE_CALIB_ROWS`) close the 6-9 % KL gap between ktquant
`rad-convert` levels and the shipped KTQ-V1 27B 2.50 (w396: the gap is the missing swj)?

Pipeline (box2 = rows + KL reads, dad1 = encode):
1. `mkcorpus409.py POOLS CALIB.jsonl OUT 1000000 409` : the calib **fit** pool (551 docs / 919,930 tokens, so the whole pool), seed-409 order, `corpus.jsonl` + `docs.json`
   (`data/w409/docs.json`; ledger use `w409-swj-rows`).
2. `run409.sh cal CORPUS 16384 "0:16 16:32 32:48 48:64"` : radiance 2.10.1 + `pr/calib-rows` 844e15a9 (HIP, gfx1201), Qwen3.8-27B bf16, TP2 on two cards,
   one full corpus pass per 16-layer slice (`calib-layers`; the rows of a slice, ~1.1 GB a layer at 16384 rows, sit in host RAM until written).
3. `post409.sh` -> `rows2swjacts.py ROWS_DIR OUT --layers LO:HI`: `rows.r<rank>.<stem>.post_attention.input.bin` (RADROWS1) -> `<stem>.safetensors`, tensor `acts` [16384, 5120]
   BF16 (the layout `swj_acts=DIR` reads; same as `ktquant calib-rows`). `check409.py`: rows' Gram vs the run's Hessian file, vs w382b's `rxq.swjacts` rows.
4. `conv409.sh` (dad1): w382a's OFF recipe (`recipe-off.txt`) + `swj_acts=` on the 64 gate_up lines, `rad-convert --reuse off.rad` (only the gate_up weights are re-encoded),
   then `rad2trunk382a.py` (the read path's level layout).
5. KL: `lines-kl409.txt` (box2 w323 queue: `run343.py read`, F2-CX A + F2-XC A, bf16 KV, gen-masked) and `anakl409.py` (paired HL, 90 % doc bootstrap).

Results: `data/w409/` and `rad-local/workers/out/w409.md`.
