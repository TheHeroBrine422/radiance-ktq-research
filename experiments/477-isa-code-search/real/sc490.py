#!/usr/bin/env python3
"""sc490.py K SPECFILE [NP] (colo): best i.i.d. scale of each arm (unit-rms value table), 24 rings of 8 tiles (mad L16: the same tiles one by one), seed 556, exact, 9 scales, parabola through the 5 nearest the best -> iid.json "K|name". SPECFILE as rc490r.py's."""
import sys, json, subprocess, os, math, numpy as np
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); B = "/data/work/w490/paths/"; K = sys.argv[1]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 14; R = [round(.9 + .02 * i, 2) for i in range(9)]; os.makedirs(H + "/sc", exist_ok=True)
A = [("mad16", "16", "mad")] + [(n, l, p) for k, n, l, p in (l.rstrip("\n").split("\t") for l in open(sys.argv[2]) if l.strip()) if float(k) == float(K)]; c0 = dict(zip((1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6), (.88, .965, 1.005, 1.035, 1.05, 1.07, 1.08, 1.115, 1.13)))[float(K)]
bs = float(np.interp(float(K), (1, 2, 2.5, 3, 3.5, 4, 5), (.88, 1.01825, 1.03425, 1.05216, 1.09, 1.12804, 1.15)))
def rms(ty, a, m): s = np.arange(65536 * 16, dtype=np.int64); u = s & 65535; S = (s >> 8 & 255) | (s >> 12 & 255) << 8; h = ((u * (a & 65535) + S & 65535) | (u * (a >> 16) + S & 65535) << 16) & (0xFCFCFCFC if m else 0xFFFFFFFF); return sum((h >> 8 * j & 255) for j in range(4)).std()
def run(j):
    n, l, p, i = j; b, *x = p.split(":"); o = f"{H}/sc/{n}.{'_'.join(x)}@{K}@{i}"; e = ["mask=1"] if x[1:] == ["m"] else []
    c = [B + {"mad": "lb_mad", "pkb": "lb_13", "n8": "lb_n8"}[b], "enc=" + ("exact" if l == "16" else "chain"), "nt=" + ("8" if l == "16" else "1"), f"K={K}", "L=" + l, "seed=556", f"first={i}", "rel=" + ",".join(map(str, R)), "out=" + o] + ([] if l == "16" else ["R=128", "D=128", "M=262144", "stream=2048", "dd=1"]) + (["A=" + x[0]] if b == "pkb" else ["n8=" + x[0]] if b == "n8" else []) + e
    if not os.path.exists(o): subprocess.run(c, check=True, stderr=subprocess.DEVNULL)
    return [np.mean(r["D"]) for r in json.load(open(o))["res"]]
with ThreadPoolExecutor(NP) as ex:
    J = [(*a, 8 * r) for a in A for r in range(24)]; d = list(ex.map(run, J)); f = H + "/iid.json"; iid = json.load(open(f)); m = None
    for q, a in enumerate(A):
        y = np.mean(d[24 * q:24 * q + 24], 0); k = min(max(int(y.argmin()), 2), len(R) - 3); c = np.polyfit(R[k - 2:k + 3], y[k - 2:k + 3], 2); best = -c[1] / 2 / c[0]
        # lb490's units: n8 rel x c0(K) is already the unit-rms scale; mad and pkb: rel x base_scale(K) x step x rms of the byte sum
        qs = (1 + 750 / 1024) / 256
        if a[2].startswith("n8"): s = best * c0
        elif a[2].startswith("pkb"): x = a[2].split(":"); s = best * bs * qs * rms(13, int(x[1], 16), len(x) > 2)
        else: u = np.arange(65536) * 0xD0474B + 0x2545F491 & 0x3F3F3F3F; s = best * bs * 4 * qs * sum(u >> 8 * j & 255 for j in range(4)).std()
        iid[f"{float(K):g}|{a[0]}"] = round(float(s), 5); print(f"K {K} {a[0]:8s} best rel {best:.4f} unit-rms scale {s:.5f} gain over mad16 {-math.log(np.polyval(c, best) / (m or np.polyval(c, best)), 4):+.4f}", flush=True); m = m or np.polyval(c, best)
    json.dump(iid, open(f + ".part", "w")); os.replace(f + ".part", f); print("SCDONE")
