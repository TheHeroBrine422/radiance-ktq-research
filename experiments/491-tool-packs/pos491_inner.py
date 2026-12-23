#!/usr/bin/env python3
"""qad323.py --eval-only with a per-position record: qad323's argv; OUT/pos.npz gets, per document (key <doc> for calib, else <golden>:<doc>), the scored positions,
their KL and the student's top-1 token."""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import qad323  # noqa: E402
Q = qad323.Q
REC = {}


def seg_pos(stu, g, it, a, b, prev):
    gi, i = it; gold = g[gi]
    h, nxt = Q.run_segment(stu, gold.ids(i, a, b), a, prev)
    j, r = gold.scored(i, a, b); dev = h.device
    if len(j) == 0: return torch.zeros((), device=dev), 0, nxt
    h = h[torch.from_numpy(j - a).to(dev)]
    tid, tlp, ptail = Q.gold_targets(gold, r, dev)
    if stu.v2row is not None: tid = stu.v2row[tid]
    kl, top, ch = [], [], Q.KL_CHUNK[0]
    for c in range(0, len(j), ch):
        x = h[c:c + ch]
        kl.append(Q.chunk_kl(x, stu.head, tid[c:c + ch], tlp[c:c + ch], ptail[c:c + ch], True))
        top.append((stu.head(x) if isinstance(stu.head, torch.nn.Module) else F.linear(x, stu.head)).float().argmax(-1))
    kl, top = torch.cat(kl), torch.cat(top)
    if stu.v2row is not None:                                   # stored head rows -> vocab ids
        v = torch.arange(len(stu.v2row), device=stu.v2row.device)
        row2v = torch.zeros(int(stu.v2row.max()) + 1, dtype=torch.long, device=v.device); row2v[stu.v2row] = v
        top = row2v[top]
    REC.setdefault(str(i) if gold.name == "calib" else f"{gold.name}:{i}", []).append((j, kl.double().cpu().numpy(), top.cpu().numpy()))
    return kl.sum(), len(j), nxt


Q.seg_loss = seg_pos
try:
    Q.main()
finally:
    out = sys.argv[1]; z = {}
    for i, v in REC.items():
        for n, k in enumerate(("j", "kl", "stop")): z[f"{k}_{i}"] = np.concatenate([x[n] for x in v])
    np.savez_compressed(f"{out}/pos.part.npz", **z); os.replace(f"{out}/pos.part.npz", f"{out}/pos.npz")
