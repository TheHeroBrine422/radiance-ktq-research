#!/usr/bin/env python3
"""sc16.py (thor): exact mad L16's best i.i.d. scale on last490.py's scale tiles (seed 556, tiles 64 .. 255), then every L20 scale of last.log in w494's parameter: code_scale = (mad L16's step in units of its rms) / (the code's step in units of its rms); above 1 = a smaller step than mad L16's."""
import json, subprocess, os, re, numpy as np
R = [.92, .95, .98, 1., 1.02, 1.05, 1.08]; C0 = {"2": 1.005, "2.5": 1.035, "3": 1.05, "4": 1.08}; BS = {"2": 1.01825, "2.5": 1.03425, "3": 1.05216, "4": 1.12804}; QS = (1 + 750 / 1024) / 256; L = open("last.log").read(); PK = {"2": 0x9b267725, "2.5": 0xcd521f53, "3": 0x9b267725, "4": 0x932a6929}
def rp(a, m): s = np.arange(1 << 20, dtype=np.int64); u = s & 65535; S = (s >> 8 & 255) | (s >> 12 & 255) << 8; h = ((u * (a & 65535) + S & 65535) | (u * (a >> 16) + S & 65535) << 16) & (0xFCFCFCFC if m else 0xFFFFFFFF); return sum((h >> 8 * j & 255) for j in range(4)).std()
u = np.arange(65536) * 0xD0474B + 0x2545F491 & 0x3F3F3F3F; rm = sum(u >> 8 * j & 255 for j in range(4)).std()
for K in C0:
    o = f"sc/mad16@{K}"
    if not os.path.exists(o): subprocess.run(["./lb_mad", "enc=exact", "L=16", "nt=192", f"K={K}", "seed=556", "first=64", "rel=" + ",".join(map(str, R)), "out=" + o], check=True, stderr=subprocess.DEVNULL)
    y = [np.mean(r["D"]) for r in json.load(open(o))["res"]]; k = min(max(int(np.argmin(y)), 1), 5); c = np.polyfit(R[k - 1:k + 2], y[k - 1:k + 2], 2); r16 = -c[1] / 2 / c[0]; u16 = r16 * BS[K] * 4 * QS * rm; w = []
    for lm in (14, 16, 18):
        for a in ("n8", "mad", "pkb"):
            m = re.search(rf"scale K {re.escape(K)} 2\^{lm} {a}: best rel ([\d.]+)", L)
            if m: r = float(m[1]); w.append(f"{a} 2^{lm} {u16 / (r * C0[K] if a == 'n8' else r * BS[K] * QS * (4 * rm if a == 'mad' else rp(PK[K], K == '4'))):.3f}")
    print(f"K {K}: mad L16 rel {r16:.4f}, step/rms {u16:.4f}; code_scale: " + "  ".join(w))
