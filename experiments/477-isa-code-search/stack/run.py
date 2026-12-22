#!/usr/bin/env python3
"""stack/run.py NP L STREAM M DD KS SEED NTILES OUT < "name<TAB>program" lines: long-window codes in w483's chained encoder (lb490, any value table). Paired with exact L16 mad and with mad at the same window.
Gains in bits, 95 % ring bootstrap."""
import sys, os, json, math, random, subprocess
from concurrent.futures import ThreadPoolExecutor
NP, L, ST, M, DD, KS, SEED, NT, OUT = [f(x) for f, x in zip((int, int, int, int, int, str, int, int, str), sys.argv[1:10])]; os.makedirs("stk", exist_ok=True); W = ST // 256; lines = [l.rstrip("\n").split("\t")[-2:] for l in sys.stdin if l.strip() and l[0] != "#"]
def sh(c): r = subprocess.run(c.split(), capture_output=True, text=True); assert r.returncode == 0, c + r.stderr; return json.loads(r.stdout)["res"]
codes = {}
for i, (n, p) in enumerate(lines): t = f"stk/{OUT}_{i}.f32"; subprocess.run(["./isearch_climb", "dump", f"L={L}", f"out={t}"], input=n + "\t" + p + "\n", text=True, check=True); codes[f"{i}:{n}"] = (t, p)
def job(a):
    arm, K, i = a
    if arm == "mad16": r = sh(f"./lb_mad enc=exact L=16 K={K} seed={SEED} nt={W} first={i * W} rel=0.98,1,1.02"); return a, {x["rel"]: x["D"] for x in r}
    c = "./lb_mad" if arm == "mad" else f"./lb_99 tab={codes[arm][0]}"; r = sh(f"{c} enc=chain R=128 D=128 K={K} seed={SEED} rel=0.94,0.96,0.98,1,1.02 M={M} first={i * W} nt=1 L={L} dd={DD} stream={ST}"); return a, {x["rel"]: x["D"] for x in r}
R = NT // W
with ThreadPoolExecutor(NP) as ex, open(f"stk/{OUT}.txt", "a") as fo:
    for K in KS.split(","):
        D = {}
        for (arm, k, i), r in ex.map(job, [(arm, K, i) for i in range(R) for arm in ["mad16", "mad"] + list(codes)]):
            for rel, d in r.items(): D.setdefault((arm, rel), {})[i] = sum(d) / len(d)
        best = {}
        for (arm, rel), d in D.items():
            m = sum(d.values()) / R
            if arm not in best or m < best[arm][0]: best[arm] = (m, rel, d)
        g = lambda a, b, ix: -math.log(sum(a[i] for i in ix) / sum(b[i] for i in ix), 4); rnd = random.Random(1)
        def ci(a, b): v = sorted(g(a, b, [rnd.randrange(R) for _ in range(R)]) for _ in range(400)); return f"{g(a, b, range(R)):+.4f} [{v[10]:+.4f}, {v[389]:+.4f}]"
        h = f"K {K} L {L} ring {W} tiles, M {M} dd {DD}, seed {SEED}, {R * W} tiles; mad16 K_eff {-math.log(best['mad16'][0], 4):.4f}"; print(h); fo.write(h + "\n")
        for arm in sorted(best, key=lambda a: best[a][0]):
            if arm != "mad16": l = f"  {arm:44s} over mad L16 {ci(best[arm][2], best['mad16'][2])}  over mad same window {ci(best[arm][2], best['mad'][2])}  rel {best[arm][1]}  {codes[arm][1] if arm in codes else ''}"; print(l, flush=True); fo.write(l + "\n")
        fo.flush()
