#!/usr/bin/env python3
"""goldwin314.py OUT.npz (box2) -- w314: sampled 13-gram window hashes (dd252's hash, a 1/16 sample = (h & 15) == 0, a subset of dd252's 1/4 sample) of the tokens of every golden /
training token file under /data/q27 (tokens.i32 beside a kld.json). The fresh pools' xcorp / xgap candidates are rejected when they hit it (a document already recorded in any golden)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = np.uint64(0x9E3779B97F4A7C15); K = 13


def windows(t):
    n = len(t)
    if n < K: return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        acc = np.zeros(n - K + 1, np.uint64)
        for k in range(K): acc = acc * P + t[k:n - K + 1 + k]
        acc ^= acc >> np.uint64(29); acc = acc * np.uint64(0xBF58476D1CE4E5B9); acc ^= acc >> np.uint64(32)
    return acc


out = []; files = []
for root, ds, fs in os.walk("/data/q27"):
    ds[:] = [d for d in ds if d not in ("venv", "models", "L", "levels309", "levels", "arms", "pools314")]
    if "tokens.i32" in fs and os.path.getsize(os.path.join(root, "tokens.i32")) > 100000: files.append(os.path.join(root, "tokens.i32"))
tot = 0
for p in sorted(files):
    m = np.memmap(p, np.int32, "r"); acc = []
    for a in range(0, len(m), 4_000_000):       # chunks overlap by K-1 tokens (a window never crosses a chunk edge unseen; document edges do not matter for a 1/16 sample)
        w = windows(np.asarray(m[a:a + 4_000_000 + K - 1])); acc.append(np.unique(w[(w & np.uint64(15)) == 0]))
    u = np.unique(np.concatenate(acc)); out.append(u); tot += len(m)
    print(p, len(m), len(u), flush=True)
u = np.unique(np.concatenate(out))
np.savez(sys.argv[1] + ".part.npz", vals=u, files=np.array(files)); os.replace(sys.argv[1] + ".part.npz", sys.argv[1])
print(len(files), "files", tot, "tokens", len(u), "unique sampled windows")
