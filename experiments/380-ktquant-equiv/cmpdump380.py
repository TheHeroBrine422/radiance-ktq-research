#!/usr/bin/env python3
"""cmpdump380.py DUMPDIR(S).. -- ours vs ktquant stage dump (dump380.sh): regularised weight (post global scale), su, sv, g_scale."""
import sys, os, numpy as np
for d in sys.argv[1:]:
    o, k = f"{d}/ours", f"{d}/ktq"
    ro = np.fromfile(f"{o}/reg.f32", dtype=np.float32); rk = np.fromfile(f"{k}/reg.f32", dtype=np.float32)
    so = np.fromfile(f"{o}/su.f32", dtype=np.float32); sk = np.fromfile(f"{k}/su.f32", dtype=np.float32)
    vo = np.fromfile(f"{o}/sv.f32", dtype=np.float32); vk = np.fromfile(f"{k}/sv.f32", dtype=np.float32)
    go = float(open(f"{o}/g_scale.txt").read()); gk = None
    for l in open(f"{d}/ktq.err"):
        if "g_scale" in l: gk = float(l.split()[-1])
    def st(a, b):
        df = np.abs(a.astype(np.float64) - b); m = np.abs(a) > 0
        return f"equal {np.mean(a == b)*100:6.2f}%  maxabs {df.max():.3e}  max rel {np.max(df[m]/np.abs(a[m])):.3e}  ulp-ish mean rel {np.mean(df[m]/np.abs(a[m])):.3e}"
    print(os.path.basename(d.rstrip('/')))
    print("  g_scale  ours %.17g  ktq %.17g  rel diff %.3e" % (go, gk, abs(go - gk) / go))
    print("  su  ", st(so.ravel(), sk.ravel()))
    print("  sv  ", st(vo.ravel(), vk.ravel()))
    print("  reg ", st(ro, rk))
