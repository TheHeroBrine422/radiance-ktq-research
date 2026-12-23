#!/usr/bin/env python3
"""tied.py K NP OUT [kind n] < programs (first op a dot8 / dot4 of the state): how good could the value function of t be? t = the first op's result; the start = the program's own values averaged over equal t,
then Lloyd with one free value per distinct t."""
import sys, subprocess, numpy as np
K, NP, OUT = sys.argv[1:4]; import re
u = np.arange(65536, dtype=np.int64); N = [(u >> (4 * j)) & 15 for j in range(4)]; B = [u & 255, u >> 8]
sg = lambda x, b: x - ((x >> (b - 1)) << b)
names = open("ops.h").read(); O = re.findall(r"X\((\w+),T", names)
for q, l in enumerate(sys.stdin):
    c = l.rstrip("\n").split("\t"); h, s1, *_ = c[-1].split("/"); f = s1.split(","); op = O[int(f[0])]; rev = h.split(",")[3] == "1"; w = [int(x) for x in f[1:4]]; k = [int(x, 16) for x in f[9:12]]
    if not op.startswith("DOT") or w.count(1) != 1 or w[2] == 1: continue
    us = 0 if w[0] == 1 else 1; C = k[1 - us]; four = op.startswith("DOT8"); su = op.endswith("8I") or op.endswith("4I") or (op.endswith("UI") and us == 1); sc = op.endswith("8I") or op.endswith("4I") or (op.endswith("UI") and us == 0)
    bits = 4 if four else 8; x = u if not rev else np.array([int(f"{i:016b}"[::-1], 2) for i in range(65536)]); t = sum((sg((x >> (bits * j)) & (2 ** bits - 1), bits) if su else (x >> (bits * j)) & (2 ** bits - 1)) * (sg(np.int64((C >> (bits * j)) & (2 ** bits - 1)), bits) if sc else (C >> (bits * j)) & (2 ** bits - 1)) for j in range(16 // bits))
    subprocess.run(["./isearch_climb", "dump", "out=tied.f32"], input=c[-2] + "\t" + c[-1] + "\n", text=True, check=True); v = np.fromfile("tied.f32", np.float32); _, ix = np.unique(t, return_inverse=True); n = ix.max() + 1
    m = np.bincount(ix, v) / np.bincount(ix); m[ix].astype(np.float32).tofile("tied_in.f32"); ix.astype(np.int32).tofile("tied_ix.i32")
    r = subprocess.run(["./lloyd", K, "tied_in.f32", f"{OUT}_{q}.f32", "8", "8192", NP, "2048", "20", "0", "tied_ix.i32"], capture_output=True, text=True).stdout.split("\n"); g = [x.split()[3] for x in r if x.startswith("iter")]
    print(f"{c[-2]} weights {C:x} distinct t {n}, spread within t {np.abs(v - m[ix]).max():.1f}: start {g[0]}, after Lloyd {g[-1]} | {c[-1]}", flush=True)
