#!/usr/bin/env python3
"""fold4.py KS HV [L] [BEAM] [NFINAL] (colo; /data/work/lead-fold) -- per-byte statistics, unit search on #254's search tiles (32), final on its seed-777 tiles; -> res/*.json"""
import json, os, subprocess, sys
import numpy as np
W = "/data/work/lead-fold"; T = "/data/work/w260/tiles"; kS, hv = map(int, sys.argv[1:3]); L = int(sys.argv[3]) if len(sys.argv) > 3 else 32
beam = int(sys.argv[4]) if len(sys.argv) > 4 else 2048; NF = int(sys.argv[5]) if len(sys.argv) > 5 else 256; J = os.environ.get("J", "8")
KT = [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED]; U = np.uint32
def h(x, K):
    r16 = (x >> U(16)) | (x << U(16))
    if hv in (2, 3):
        if hv == 3: x = x ^ r16 ^ (x >> U(9))
        r = x * U(0x0369D275); return r ^ (r >> U(4))
    if hv == 1: x = x ^ r16 ^ (x >> U(9))
    if hv == 6: x = x ^ (x >> U(16))
    r = x * U(K)
    if hv == 4: r = r + (x >> U(24))
    if hv == 5: r = r + r16
    if hv == 7: r = r + (x >> U(16))
    return (r & U(0x87878787)) * U(0x11) + r
rng = np.random.default_rng(1); x = rng.integers(0, 2 ** 32, 1 << 20, dtype=np.uint32) & U(0xFFFFFFFF if L == 32 else (1 << L) - 1)
q = np.stack([((h(x, K)[:, None] >> (U(8) * np.arange(4, dtype=np.uint32))) & U(255)) for K in KT]).astype(float)   # phase, sample, byte
ctr = float(q.mean()); sd = float(q.std())
hist = [len(np.unique(((h((x & ~U((1 << kS) - 1)) | U(5), KT[0]) >> U(8 * b)) & U(255)))) for b in range(4)]       # values of byte b for ONE fixed set of new bits over all histories
tag = f"k{kS}-hv{hv}-L{L}-b{beam}"; os.makedirs(f"{W}/res", exist_ok=True)
def run(u, tiles, n, name):
    o = f"{W}/res/{tag}-{name}.jsonl"
    if os.path.exists(o): os.remove(o)
    subprocess.run([f"{W}/fold4", "-c", "t2", "-kS", str(kS), "-L", str(L), "-hv", str(hv), "-ctr", str(ctr), "-u", str(u), "-i", f"{T}/{tiles}", "-N", str(n), "-o", o, "-j", J, "-beam", str(beam)], check=True, stderr=subprocess.DEVNULL)
    r = sorted((json.loads(l) for l in open(o)), key=lambda j: j["t"]); assert len(r) == n and all(j["ok"] for j in r); return np.array([j["D"] / 256 for j in r]), sum(j["sec"] for j in r) / n
u0 = 1 / sd; us = [u0 * f for f in (0.94, 1.0, 1.06, 1.12, 1.18)]; d = [run(u, "w260_search512.bin", 32, "s")[0].mean() for u in us]
while int(np.argmin(d)) == len(us) - 1 and us[-1] < 2 * u0: us.append(us[-1] * 1.06); d.append(run(us[-1], "w260_search512.bin", 32, "s")[0].mean())
while int(np.argmin(d)) == 0 and us[0] > u0 / 2: us.insert(0, us[0] / 1.06); d.insert(0, run(us[0], "w260_search512.bin", 32, "s")[0].mean())
i = int(np.argmin(d))
if 0 < i < len(us) - 1: a, b, _ = np.polyfit(np.log(us[i - 1:i + 2]), np.log(d[i - 1:i + 2]), 2); u = float(np.exp(-b / 2 / a))
else: u = us[i]
D, sec = run(u, "w260_final2048.bin", NF, "f"); np.save(f"{W}/res/{tag}.npy", D)
r = dict(tag=tag, K=kS / 4, hv=hv, L=L, beam=beam, n=NF, unit_x_sd=u * sd, edge=not 0 < i < len(us) - 1, centre=ctr, byte_mean=[round(v, 2) for v in q.mean((0, 1))], byte_sd=[round(v, 2) for v in q.std((0, 1))], values_over_histories=hist, D=float(D.mean()), Keff=float(-np.log(D.mean()) / np.log(4)), sec_per_tile=sec)
json.dump(r, open(f"{W}/res/{tag}.json", "w")); print(json.dumps(r), flush=True)
