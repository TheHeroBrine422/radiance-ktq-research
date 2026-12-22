#!/usr/bin/env python3
"""gf2l20.py gf2_L16.i16 OUTDIR [N]: GF(2)-linear codes at L = 20: dyluhn's map with random extra taps on the four older bits, and random triangular maps. Writes f32 tables and prints gx lines."""
import sys, numpy as np
from statistics import NormalDist
a = np.fromfile(sys.argv[1], np.int16).astype(float); out, N = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6; rng = np.random.default_rng(49020); L = 20
u, idx = np.unique(a, return_inverse=True); print("# distinct values", len(u), file=sys.stderr); nb = int(round(np.log2(len(u))))
z = np.array([NormalDist().inv_cdf((i + .5) / 4096) for i in range(4096)], np.float32); s = np.arange(1 << L, dtype=np.uint32)
def par(x): 
    x = x.copy()
    for b in (16, 8, 4, 2, 1): x ^= x >> np.uint32(b)
    return (x & 1).astype(np.int64)
rows = []
# rank -> index: linear over GF(2) up to a constant
o = np.argsort(a, kind="stable"); 
if len(u) == 4096:
    c = idx[0]; lin = all((idx[i] ^ c) ^ (idx[j] ^ c) == (idx[i ^ j] ^ c) for i, j in rng.integers(0, 65536, (4000, 2))); print("# dyluhn linear:", lin, file=sys.stderr)
    if lin: rows = [sum(((int(idx[1 << b] ^ c) >> (11 - r)) & 1) << b for b in range(16)) for r in range(12)]
def emit(name, rw):
    i = np.zeros(1 << L, np.int64)
    for m in rw: i = i * 2 + par(s & np.uint32(m))
    f = f"{out}/{name}.f32"; z[i].tofile(f); print(f"{name}\tf32:{f}")
for k in range(N if rows else 0): emit(f"gf2x{k}", [r | int(rng.integers(0, 16)) << 16 for r in rows])
for k in range(N): emit(f"gf2r{k}", [(1 << j) | int(rng.integers(0, 1 << (L - 1 - j))) << (j + 1) for j in range(12)])
