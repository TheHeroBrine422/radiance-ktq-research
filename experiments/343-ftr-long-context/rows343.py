#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""rows343.py OUT.npz GOLDEN DOCS.json [qad323 student flags incl. --level / --Q] (w343) -- per-row KL (the python read's forward, segments of --Q tokens carrying
the state, scored rows only) of every listed document of GOLDEN -> OUT.npz {"d<i>_pos": positions, "d<i>_kl": per-row KL}. For per-turn reads (LC-A turn slope)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import qad323                                   # noqa: E402
Q = qad323.Q
import torch
out, gdir, dj = sys.argv[1:4]
a = Q.parser().parse_args([os.path.dirname(os.path.abspath(out))] + sys.argv[4:] + ["--eval-only", "sets"])
if a.a8_int8: a.a8 = True
torch.cuda.set_device("cuda:0"); log = lambda s, *_: print(s, flush=True)
Q.mad_int_form()
if a.conv == "shift": Q.qmodel.use_shift_conv()
if a.compile_ew: Q.set_dynamo_limit(a.dynamo_limit); Q.qmodel.use_compiled_elementwise()
stu = Q.build_student(a, "cuda:0", log)
Q.apply196(a, stu, log); Q.ATTN_GQA[0] = a.attn_gqa; Q.apply_remap(a, stu, log); Q.use_seg_attention(stu)
if a.compile_scales: Q.use_compiled_scales(stu, a.a8, a.a8_int8, a.dynamo_limit)
elif a.a8: Q.use_a8(stu, a.a8_int8)
if a.init: stu.load_state(torch.load(a.init, weights_only=False)["state"])
gold = Q.D.Gold(gdir); res = {}
with torch.no_grad():
    for i in json.load(open(dj)):
        n = gold.ntok(i); stu.kvbuf = n > 16384; stu.kv_cap = n if n > 16384 else 0
        prev, p, P_, K_ = None, 0, [], []
        while p < n:
            e = min(n, p + a.Q); v, m, prev = Q.seg_loss(stu, [gold], (0, i), p, e, prev, per_row=True)
            if m: j, _ = gold.scored(i, p, e); P_.append(np.asarray(j, np.int64)); K_.append(v.float().cpu().numpy())
            p = e
        stu.kvbuf = False; stu.kv_cap = 0
        res[f"d{i}_pos"] = np.concatenate(P_) if P_ else np.zeros(0, np.int64); res[f"d{i}_kl"] = np.concatenate(K_) if K_ else np.zeros(0, np.float32)
        log(f"doc {i}: {n} tokens, {len(res[f'd{i}_kl'])} rows, KL sum {float(res[f'd{i}_kl'].sum()):.4f}")
np.savez(out + ".part.npz", **res); os.replace(out + ".part.npz", out)
log("ROWS343 DONE " + out)
