#!/usr/bin/env python3
"""cov490.py (thor, after paths490.py): which n8 constants cover which rates, L20, 8-tile rings, w484's cov20 tiles for the read.
Rule fixed before any run (12-22 7:20 PM CT):
  pool: the 5 finalists of each L20 pick (K 2, 2.5, 3, 4) and the best 5 of different restarts of the climbs at K 1, 1.5, 1.75, 5, 6. Selection: seed 556, 2^15 paths, rings 0 .. 5, 13 rates; values as they are (e), and from K 3.5 also masked (m: h & FCFCFCFC, exact in int8).
  for 1, 2, 3, 4 constant sets: the choice (each rate takes its best member) with the lowest mean loss against the best of the pool at each rate, over all rates; from K 4 up the masked form counts (the int8 kernels round the other one).
  read: seed 3031, 512 tiles, 2^15 paths: every member of the 1-, 2- and 3-set choices at 15 rates in e, m (K >= 3) and i (the rounded int8 values, code defined by them) forms, against mad L20 on the same tiles; scale: parabola on rings 6 .. 13 of seed 556."""
from paths490 import *
import itertools, random
RS = "1 1.25 1.5 1.75 2 2.5 3 3.5 4 4.5 5 5.5 6".split(); RR = "1 1.25 1.5 1.75 2 2.125 2.5 2.75 3 3.5 4 4.5 5 5.5 6".split(); X = {"e": "", "m": " mask=1", "i": " i8=1"}
def job(c, f, K, seed, first, rel, tag): return ("n8", K, 20, 32768, seed, first, rel, f"dd=1 n8={c}{X[f]}", f"{tag}/{c}.{f}@{K}@{first}.{rel}") if c else ("mad", K, 20, 32768, seed, first, "1", "dd=1", f"{tag}/mad@{K}@{first}")
g = lambda a, b: -math.log(a / b, 4)
def boot(u): r = random.Random(1); f = lambda q: g(sum(a for a, _ in q), sum(b for _, b in q)); s = sorted(f([r.choice(u) for _ in u]) for _ in range(1000)); return f"{f(u):+.4f} [{s[25]:+.4f}, {s[974]:+.4f}]"
def main(ex):
    os.makedirs("cs", exist_ok=True); os.makedirs("c20", exist_ok=True); pool = []
    for K in ("2", "2.5", "3", "4"): pool += [x[2] for x in json.load(open(f"pick.L20.K{K}.json"))["final"]]
    for K in ("1", "1.5", "1.75", "5", "6"):
        seen = set()
        for l in sorted(open(f"c/L20_K{K}.txt"), key=lambda l: float(l.split("\t")[0])):
            t = l.rstrip("\n").split("\t"); c = code(t[-1]); k = t[1] + t[2] + "".join(c.split(",")[1:3])
            if k not in seen and len(seen) < 5: seen.add(k); pool.append(c)
    pool = list(dict.fromkeys(pool)); say(f"cov: pool {len(pool)}")
    F = lambda K: ("e", "m") if float(K) >= 3.5 else ("e",)
    J = [(c, f, K, r) for K in RS for c in [""] + pool for f in (F(K) if c else "e") for r in range(6)]; d = ex.map(ring, [job(c, f, K, 556, 8 * r, "1", "cs") for c, f, K, r in J]); T = {}
    for (c, f, K, r), v in zip(J, d): T[c, f, K] = T.get((c, f, K), 0) + v[0]
    U = lambda K: "m" if float(K) >= 4 else "e"; G = {(c, K): g(T[c, U(K), K], T["", "e", K]) for c in pool for K in RS}; best = {K: max(G[c, K] for c in pool) for K in RS}
    for K in RS: b = max(pool, key=lambda c: G[c, K]); say(f"select K {K}: best {b} ({U(K)}) {G[b, K]:+.4f} over mad L20")
    ch = {}
    for n in (1, 2, 3, 4):
        o = min(itertools.combinations(pool, n), key=lambda s: sum(best[K] - max(G[c, K] for c in s) for K in RS)); ch[n] = o
        say(f"{n} set(s): mean loss {sum(best[K] - max(G[c, K] for c in o) for K in RS) / len(RS):.4f}, worst {max(best[K] - max(G[c, K] for c in o) for K in RS):.4f}: " + "; ".join(f"{c} for K " + ",".join(K for K in RS if max(o, key=lambda z: G[z, K]) == c) for c in o))
    json.dump(dict(pool=pool, gain={f"{c}@{K}": v for (c, K), v in G.items()}, choice=ch), open("cov.json", "w"), indent=0)
    M = list(dict.fromkeys(c for n in (1, 2, 3) for c in ch[n]))
    for K in RR:
        fs = ("e", "m", "i") if float(K) >= 3 else ("e", "i"); B = [x[0] for x in ex.map(ring, [job("", "e", K, 3031, i, "1", "c20") for i in range(0, 512, 8)])]; o = []
        for c in M:
            for f in fs:
                e = [sum(z) for z in zip(*ex.map(ring, [job(c, f, K, 556, 8 * r, ".98,1,1.02", "cs") for r in range(6, 14)]))]; rel = para(e)[0]; D = [x[0] for x in ex.map(ring, [job(c, f, K, 3031, i, f"{rel:.4f}", "c20") for i in range(0, 512, 8)])]; o.append(f"{c} {f} x{rel:.3f} {boot(list(zip(D, B)))}")
        say(f"cov K {K} mad L20 K_eff {-math.log(sum(B) / len(B), 4):.4f}; over mad L20:\n    " + "\n    ".join(o))
    say("COV DONE")
if __name__ == "__main__":
    with ThreadPoolExecutor(NP) as ex: main(ex)
