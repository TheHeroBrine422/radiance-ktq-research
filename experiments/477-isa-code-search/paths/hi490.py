#!/usr/bin/env python3
"""hi490.py (thor): which code is best above K 4, on one set of tiles. Rule fixed before the run (12-23 2:10 AM CT):
  mad and cub at L16 (exact, one-tile rings, as shipped); mad, pkb (9b267725, 932a6929) and n8 (2ec5c, c194f: the two the coverage picked for high rates) at L20, rings of 8, 2^18 paths; pkb and n8 with byte mask fc. cub has float values, so it is an fp16-only code.
  scale: 5 scales on seed 556 rings 8 .. 23, parabola; read: seed 4040, 384 tiles. Nothing is picked on the read tiles; both constants of a form are shown.
  hi490.py top (added 12-23 2:55 AM CT, to complete the table): K 7 and 8, same tiles: mad, cub, and pkb 9b without the mask (fp16 activations only; with it pkb has mad's 253 values and the same cap), no n8, wider scale grid (the cap of 253 values moves the best scale up)."""
import os; os.environ.setdefault("NP", "38")
from uu490 import *
TOP = sys.argv[1:] == ["top"]; R = [.9, 1., 1.1, 1.2, 1.3] if TOP else [.92, .96, 1., 1.04, 1.08]; s = np.arange(65536, dtype=np.uint64); h = s * np.uint64(0x8CE21D) & np.uint64(0xFFFFFFFF); q = sum((h >> np.uint64(8 * i) & np.uint64(255)).astype(float) * (0x0F101010 >> 8 * i & 255) for i in range(4)) - 8031
v = q * 1.0520e-4; v = v + v ** 3; v = (v - v.mean()) / v.std() * 4000; assert abs(v).max() < 32767; np.round(v).astype(np.int32).tofile("cub.tab"); os.makedirs("hit" if TOP else "hi", exist_ok=True)
A = {"mad L16": ("mad", 16, ""), "cub L16": ("tab", 16, "tab=cub.tab"), "mad L20": ("mad", 20, ""), "pkb 9b L20": ("13", 20, "A=9b267725 mask=1"), "pkb 93 L20": ("13", 20, "A=932a6929 mask=1"), "n8 2ec5c L20": ("n8", 20, "n8=2ec5c,0,0,4a138a,540e298b mask=1"), "n8 c194f L20": ("n8", 20, "n8=c194f,0,0,5d0301,40c76afd mask=1")}
if TOP: A = {k: v for k, v in A.items() if k[:2] != "n8" and k[:3] != "pkb"}; A["pkb 9b L20 no mask"] = ("13", 20, "A=9b267725")
def one(j):
    a, K, seed, i, rel = j; b, L, x = A[a]; o = f"{'hit' if TOP else 'hi'}/{a.replace(' ', '_')}@{K}@{seed}@{i}" + ("" if "," in rel else "." + rel)
    if L == 20: return ring((b, K, 20, 1 << 18, seed, i, rel, ("dd=1 " + x).strip(), o))
    if not os.path.exists(o):
        p = subprocess.run(["./lb_" + b, "enc=exact", "L=16", "nt=8", f"K={K}", f"seed={seed}", f"first={i}", f"rel={rel}", f"out={o}"] + x.split(), capture_output=True, text=True); assert p.returncode == 0, p.stderr
    return [sum(r["D"]) / 8 for r in json.load(open(o))["res"]]
with ThreadPoolExecutor(NP) as ex:
    for K in ("7", "8") if TOP else ("4.5", "5", "5.5", "6"):
        D = {}; u = {}
        for a in A:
            y = np.sum(list(ex.map(one, [(a, K, 556, 8 * r, ",".join(map(str, R))) for r in range(8, 24)])), 0); k = min(max(int(y.argmin()), 1), 3); c = np.polyfit(R[k - 1:k + 2], y[k - 1:k + 2], 2); u[a] = min(1.35 if TOP else 1.1, max(.85 if TOP else .9, float(-c[1] / 2 / c[0])))
            D[a] = [x[0] for x in ex.map(one, [(a, K, 4040, 8 * r, f"{u[a]:.4f}") for r in range(48)])]
        say(f"high K {K}: mad L16 K_eff {g(sum(D['mad L16']) / 48, 1):.4f}; over mad L16: " + "; ".join(f"{a} {ci(list(zip(D[a], D['mad L16'])))} (rel {u[a]:.3f})" for a in A if a != "mad L16"))
say("HIGH DONE")
