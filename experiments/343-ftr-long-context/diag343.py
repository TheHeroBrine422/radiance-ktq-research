#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""diag343.py OUT [qad323 student flags] (w343) -- where the 1,024-token segmented forward departs from the unsegmented one (one card, no grad).
Env DIAG_DOCS (calib doc indices, default 464,511), DIAG_GOLD (golden dir, default calib), DIAG_QS (segment lengths, default 1024,16384).
For each doc and Q: the per-row KL on the scored rows (qad220 seg_loss per_row, the read path's forward with carried SegCache states) -> OUT/rows-<doc>-q<Q>.npy
(+ positions). Then, for the first doc: the hidden states / carried states after tokens 0..2047 computed as ONE segment vs as two 1,024-token segments
(state carried detached, as the trainers and reads do): per decoder layer the max |diff| of the layer output on positions 1024..2047 by offset band,
and of the GDN recurrent state, conv state and attention K / V at 2048 -> OUT/diag.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import qad323                                   # noqa: E402  (patches qad220)
Q = qad323.Q
import torch

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
a = Q.parser().parse_args(sys.argv[1:] + ["--eval-only", "sets"])
docs = [int(x) for x in os.environ.get("DIAG_DOCS", "464,511").split(",")]
qs = [int(x) for x in os.environ.get("DIAG_QS", "1024,16384").split(",")]
gdir = os.environ.get("DIAG_GOLD", a.calib)
if a.a8_int8: a.a8 = True                        # qad220 main()'s setup before a student build
dev = "cuda:0"; torch.cuda.set_device(dev)
log = lambda s, *_: print(s, flush=True)
Q.mad_int_form()
if a.conv == "shift": Q.qmodel.use_shift_conv()
if a.compile_ew: Q.set_dynamo_limit(a.dynamo_limit); Q.qmodel.use_compiled_elementwise()
stu = Q.build_student(a, dev, log)
Q.apply196(a, stu, log); Q.ATTN_GQA[0] = a.attn_gqa; Q.apply_remap(a, stu, log); Q.use_seg_attention(stu)
if a.compile_scales: Q.use_compiled_scales(stu, a.a8, a.a8_int8, a.dynamo_limit)
elif a.a8: Q.use_a8(stu, a.a8_int8)
gold = Q.D.Gold(gdir)
rec = {"docs": {}, "layers": []}
with torch.no_grad():
    for i in docs:
        n = gold.ntok(i); rec["docs"][i] = {"tokens": n}
        for q in qs:
            prev, p, rows = None, 0, []
            stu.kvbuf = n > 16384; stu.kv_cap = n if n > 16384 else 0
            while p < n:
                e = min(n, p + q)
                v, m, prev = Q.seg_loss(stu, [gold], (0, i), p, e, prev, per_row=True)
                j, _ = gold.scored(i, p, e)
                rows.append(np.stack([np.asarray(j, np.int64), v.float().cpu().numpy().astype(np.float64)], 1) if m else np.zeros((0, 2)))
                p = e
            r = np.concatenate(rows); np.save(f"{out}/rows-{i}-q{q}.npy", r)
            rec["docs"][i][f"q{q}"] = {"kl_sum": float(r[:, 1].sum()), "rows": int(len(r))}
            log(f"doc {i} Q {q}: KL sum {r[:, 1].sum():.6f} over {len(r)} rows")
        stu.kvbuf = False; stu.kv_cap = 0
    # one 2,048-token segment vs two 1,024-token segments on the first doc: layer outputs and carried states
    i = docs[0]; ids = gold.ids(i, 0, 2048)
    taps = list(range(len(stu.layers)))
    h1, st1, tp1 = Q.run_segment(stu, gold.ids(i, 0, 1024), 0, None, ckpt=False, taps=taps)
    h2, st2, tp2 = Q.run_segment(stu, gold.ids(i, 1024, 2048), 1024, st1, ckpt=False, taps=taps)
    H, ST, TP = Q.run_segment(stu, ids, 0, None, ckpt=False, taps=taps)
    bands = [(0, 4), (4, 16), (16, 64), (64, 256), (256, 1024)]
    for l in taps:
        a2 = tp2[l][0].float(); b2 = TP[l][0, 1024:2048].float(); d = (a2 - b2).abs().amax(-1); nb = b2.abs().amax(-1).clamp_min(1e-6)
        ent = {"layer": l, "type": stu.cfg.layer_types[l], "out_maxdiff_by_offset": {f"{x}-{y}": float((d[x:y] / nb[x:y]).max()) for x, y in bands},
               "out_first_half_seg_maxdiff": float(((tp1[l][0].float() - TP[l][0, :1024].float()).abs().amax(-1) / TP[l][0, :1024].float().abs().amax(-1).clamp_min(1e-6)).max())}
        for kind in ("rec", "conv", "kv"):
            x, y = st2.get((kind, l)), ST.get((kind, l))
            if x is None or y is None: continue
            if kind == "kv":
                xs, ys = (x.k[:, :, :x.n], x.v[:, :, :x.n]) if hasattr(x, "k") else x, (y.k[:, :, :y.n], y.v[:, :, :y.n]) if hasattr(y, "k") else y
                ent["kv_len"] = [int(xs[0].shape[2]), int(ys[0].shape[2])]
                ent["kv_maxdiff"] = [float((u.float() - w.float()).abs().max()) for u, w in zip(xs, ys)]
            else:
                ent[f"{kind}_dtype"] = str(x.dtype); ent[f"{kind}_maxdiff"] = float((x.float() - y.float()).abs().max()); ent[f"{kind}_maxabs"] = float(y.float().abs().max())
        rec["layers"].append(ent)
    rec["final_h_maxdiff_by_offset"] = {f"{x}-{y}": float((h2[x:y].float() - H[1024 + x:1024 + y].float()).abs().max()) for x, y in bands}
json.dump(rec, open(f"{out}/diag.json", "w"), indent=1)
log("DIAG343 DONE")
