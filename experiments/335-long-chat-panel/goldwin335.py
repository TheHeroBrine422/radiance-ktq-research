#!/usr/bin/env python3
"""goldwin335.py OLD.npz OUT.npz (box2) -- w335: w314's golden-window set (1/16 sample of 13-gram hashes of every tokens.i32 under /data/q27) extended with the token files
that appeared since (w314's own three goldens, w316's swj meta): union written to OUT. Same hash as goldwin314.py."""
import os, sys, numpy as np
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
z = np.load(sys.argv[1]); old = set(z["files"].tolist()); out = [z["vals"]]; files = sorted(old)
for root, ds, fs in os.walk("/data/q27"):
    ds[:] = [d for d in ds if d not in ("venv", "models", "L", "levels309", "levels", "arms")]
    if "tokens.i32" in fs:
        p = os.path.join(root, "tokens.i32")
        if os.path.getsize(p) > 100000 and p not in old:
            m = np.memmap(p, np.int32, "r"); acc = []
            for a in range(0, len(m), 4_000_000):
                w = windows(np.asarray(m[a:a + 4_000_000 + K - 1])); acc.append(np.unique(w[(w & np.uint64(15)) == 0]))
            out.append(np.unique(np.concatenate(acc))); files.append(p); print("added", p, len(m), flush=True)
u = np.unique(np.concatenate(out)); np.savez(sys.argv[2] + ".part.npz", vals=u, files=np.array(files)); os.replace(sys.argv[2] + ".part.npz", sys.argv[2]); print(len(files), "files", len(u), "windows")
