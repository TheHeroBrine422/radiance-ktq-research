#!/usr/bin/env python3
"""n8_lines.py PICKDIR: the unsigned L20 picks (pick.UU20.K*.json of paths/uu490.py) as record lines for w494's n8 kind, with test vectors, range, int8 start value, scale ratio to mad L20 -> kernel/n8_codes.tsv on stdout."""
import sys, json, os, numpy as np
C0 = {"2": 1.005, "2.5": 1.035, "3": 1.05, "4": 1.08}; BS = {"2": 1.01825, "2.5": 1.03425, "3": 1.05216, "4": 1.12804}; QS = (1 + 750 / 1024) / 256
def S(u, C, A, B, m):
    u = np.asarray(u, np.uint64); t = np.zeros(u.shape, np.uint64)
    for j in range(8): t += (u >> np.uint64(4 * j) & np.uint64(15)) * np.uint64(C >> 4 * j & 15)
    h = (t & np.uint64(0xFFFFFF)) * np.uint64(A) + np.uint64(B) & np.uint64(m); return sum((h >> np.uint64(8 * k) & np.uint64(255)).astype(np.int64) for k in range(4))
print("K\tline\tmin\tmax\tq8\tscale_over_mad_L20\tvectors u:S4")
for K in ("2", "2.5", "3", "4"):
    f = f"{sys.argv[1]}/pick.UU20.K{K}.json"
    if not os.path.exists(f): continue
    j = json.load(open(f)); p = j["pick"].split(","); assert p[1:3] == ["0", "0"] and len(p) == 5, p; C, A, B = (int(p[i], 16) for i in (0, 3, 4)); m = 0xFCFCFCFC if K == "4" else 0xFFFFFFFF
    s = S(np.arange(1 << 20), C, A, B, m); q = 4 if K == "4" else 2; b = q * round(s.mean() / q); assert b == j["bias"][0] and s.min() - b >= -513 and s.max() - b <= 510
    e = j["mad"]; u = min(1.5, max(-1.5, (e[0] - e[2]) / 2 / (e[0] - 2 * e[1] + e[2]))); r = j["rel"] * C0[K] / (s.std() * QS) / (BS[K] * (1 + .02 * u))
    print(f"{K}\tn8 c={C:06x} sg=uu d=000000 a={A:06x} b={B:08x} mask={m & 255:x} bias={b} step=1eee\t{s.min() - b}\t{s.max() - b}\t{1025 - b}\t{r:.3f}\t" + " ".join(f"{x:05x}:{int(S([x], C, A, B, m)[0])}" for x in (0, 1, 0x12345, 0xABCDE, 0x80000, 0xFFFFF)))
