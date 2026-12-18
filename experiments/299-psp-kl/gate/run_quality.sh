#!/bin/bash
# run_quality.sh -- on dad1 in /data/w299/gate: GPU half-mode psp and plain (V = I) codes of every cpu_ref npz, then quality.py
. ../env.sh; unset PSP_DEFS
for f in g_*_?.npz g_k25.npz; do
  b=${f%.npz}
  python3 gate_gpu.py $f ${b}_gpuhalf.npz half | tail -0
  python3 - <<PY
import numpy as np, sys
sys.path.insert(0, "../psp")
import exl3psp, torch
d = np.load("$f"); enc = exl3psp.Encoder("cuda:0", half_mode=True)
t = torch.from_numpy(d["x"]).cuda(); V = torch.eye(16).expand(len(t), 16, 16).contiguous().cuda()
v, i = enc.encode(t, V, float(d["K"])); np.savez("${b}_gpuplain.npz", vals=v.cpu().numpy())
PY
  python3 quality.py $f ${b}_gpuhalf.npz ${b}_gpuplain.npz
done
