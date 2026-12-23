#!/usr/bin/env python3
"""uu490.py (thor): n8 with unsigned nibbles and unsigned weights only (the one sign form w494's kernels take: the sign is part of the instruction), L20 then L24, 8-tile rings.
Rule fixed before any run (12-22 10:35 PM CT):
  values: as they are up to K 3, byte mask fc above (w494's rule; rounding costs nothing at K 3, .0065 at K 4).
  candidates at L20: the u/u codes of a new u/u-only climb (climbuu.sh, 36 restarts, seed 2600) and of the old climb of the rate, at most 2 a restart, the best 40 by fast score; plus every u/u finalist of the older picks at any rate.
    A code whose byte sum less its bias leaves -513 .. 510 is out.
  candidates at L24: the u/u climb at L24 (top 24), and the 3 best u/u L20 codes of the rate with each weight 0 .. 15 for the sixth nibble.
  pick (seed 556, 2^16 paths): 2 rings -> 20 -> 8 rings -> 7 -> rings 8 .. 31 at 3 scales -> the best at its parabola scale. K 4 and K 3 keep the handed-off code unless the best beats it there by more than .001 bit (no churn for noise).
  read (seed 2024): 2^16 and 2^18 paths (L24: 2^14 .. 2^18), against w484's mad / pkb arms on the same rings.
  second round (ROUND=b, added 10:40 PM CT after K 2.5 read .0026 below the best signed code): a new climb with 120 restarts (seed 2601), its best 40 plus the first round's 7 finalists, same ladder; it replaces the first pick only if it beats it on rings 8 .. 31 by more than .001 bit.
  cover: pool = the 7 finalists of each rate plus the u/u finalists of climbs at K 1, 1.5, 5, 6 (best 3 restarts each); selection on seed 556 rings 32 .. 55, 2^15 paths, scale 1; choice of 1, 2, 3 sets by mean loss over K 1 .. 6; read on seed 3031 (tiles read before for other codes, they picked nothing here)."""
from paths490 import *
import itertools, random
import numpy as np
KN = {"3": "2ec5c,0,0,4a138a,540e298b", "4": "c2fe1,0,0,497fa0,ea9b3857"}; EXTRA = ["2ec5c,0,0,4a138a,540e298b", "c2fe1,0,0,497fa0,ea9b3857", "d3ed3,0,0,497fa0,aababa75,448009", "d76de,0,0,4b3c83,4b763d02", "bccaf,0,0,3635a1,9211e492,7f5f65", "340d6,0,0,78a6a6,5140e4d3", "bfdfb,0,0,36344e,132dba5b,8082"]
RB = os.environ.get("ROUND", ""); msk = lambda K: float(K) > 3; g = lambda a, b: -math.log(a / b, 4)
def fold(c):
    """D into B: with both signs off t = D + sum < 2^24 + small; B += D*A holds when no window wraps, checked here"""
    p = c.split(","); 
    if len(p) < 6: return c
    C, A, B, D = (int(p[i], 16) for i in (0, 3, 4, 5)); top = 15 * sum(C >> 4 * j & 15 for j in range(6)); return f"{p[0]},0,0,{p[3]},{(B + D * A) & 0xFFFFFFFF:x}" if D + top < 1 << 24 else c
def s4(c, L, m):
    p = c.split(","); C, A, B = int(p[0], 16), int(p[3], 16), int(p[4], 16); D = int(p[5], 16) if len(p) > 5 else 0; u = np.arange(1 << L, dtype=np.uint64); t = np.full(1 << L, D, np.uint64)
    for j in range(6): t += (u >> np.uint64(4 * j) & np.uint64(15)) * np.uint64(C >> 4 * j & 15)
    h = (t & np.uint64(0xFFFFFF)) * np.uint64(A) + np.uint64(B); h &= np.uint64(0xFCFCFCFC if m else 0xFFFFFFFF); s = sum((h >> np.uint64(8 * j) & np.uint64(255)).astype(np.int64) for j in range(4)); q = 4 if m else 2; b = q * round(s.mean() / q); return b, int(s.min()) - b, int(s.max()) - b
def ok(c, L, K): b, lo, hi = s4(c, L, msk(K)); return lo >= -513 and hi <= 510
def top(f, n, per=2):
    r = []; k = {}
    for l in sorted(open(f), key=lambda l: float(l.split("\t")[0])) if os.path.exists(f) else []:
        t = l.rstrip("\n").split("\t"); c = code(t[-1])
        if c.split(",")[1:3] != ["0", "0"]: continue
        c = fold(c); q = t[1] + t[2]
        if c in r or k.get(q, 0) >= per: continue
        k[q] = k.get(q, 0) + 1; r.append(c)
        if len(r) == n: break
    return r
def cand(K, L):
    if L == 20 and RB: r = top(f"c/UU20{RB}_K{K}.txt", 40) + [x[2] for x in json.load(open(f"pick.UU20.K{K}.json"))["final"]]
    elif L == 20: r = top(f"c/UU20_K{K}.txt", 28) + top(f"c/L20_K{K}.txt", 12) + [fold(c) for c in EXTRA]
    else: r = top(f"c/UU24_K{K}.txt", 24) + [",".join([f"{int(x[2].split(',')[0], 16) & 0xFFFFF | n << 20:x}"] + x[2].split(",")[1:]) for x in json.load(open(f"pick.UU20.K{K}.json"))["final"][:3] for n in range(16)]
    return [c for c in dict.fromkeys(r) if ok(c, L, K)]
def st(ex, cs, K, L, a, b, rel="1"): m = " mask=1" if msk(K) else ""; d = stage(ex, [c + m for c in cs], K, L, a, b, rel); return {c: d[c + m] for c in cs}
def pickuu(ex, K, L):
    fn = f"pick.UU{L}{RB}.K{K}.json"; KEEP = [json.load(open(f"pick.UU20.K{K}.json"))["pick"]] if RB else [KN.get(K)]
    if os.path.exists(fn): return json.load(open(fn))
    cs = cand(K, L); a = st(ex, cs, K, L, 0, 2); k1 = sorted(cs, key=lambda c: a[c][0])[:20]; b = st(ex, k1, K, L, 0, 8); k2 = sorted(k1, key=lambda c: b[c][0])[:7]
    if L == 20: k2 += [c for c in KEEP if c and c not in k2]
    e = st(ex, k2, K, L, 8, 32, ".98,1,1.02"); f = sorted((para(v)[1], para(v)[0], c) for c, v in e.items()); mad = stage(ex, [""], K, L, 8, 32, ".98,1,1.02", "mad", "MA=d0474b")[""]; w = f[0]
    if L == 20 and KEEP[0]: k = next(x for x in f if x[2] == KEEP[0]); w = f[0] if g(f[0][0], k[0]) > .001 else k
    say(f"uu pick K {K} L{L}{' masked' if msk(K) else ''}: {len(cs)} candidates"); [say(f"  {c} rel {r:.4f} over mad {g(d, para(mad)[1]):+.4f} bias, range {s4(c, L, msk(K))}" + (" <- pick" if c == w[2] else "")) for d, r, c in f]
    rec = dict(pick=w[2], rel=w[1], final=f, mad=mad, bias=s4(w[2], L, msk(K))); json.dump(rec, open(fn + ".part", "w"), indent=0); os.rename(fn + ".part", fn); return rec
def readuu(ex, K, L, lm):
    P = pickuu(ex, K, L); m = " mask=1" if msk(K) else ""; n = 768 if lm <= 16 else 384
    d = [x[0] for x in ex.map(ring, [("n8", K, L, 1 << lm, 2024, i, f"{P['rel']:.5f}", f"dd=1 n8={P['pick']}{m}", f"r/p3.L{L}M{lm}-uu{RB}@{K}@{i}") for i in range(0, n, 8)])]; o = []
    for c in ("mad", "pkb", "n8") + (("uu",) if RB else ()):
        f = [f"r/p3.L{L}M{lm}-{c}@{K}@{i}" for i in range(0, n, 8)]
        if all(map(os.path.exists, f)): o.append(f"over {c} {ci([(x, json.load(open(p))['res'][0]['D'][0]) for x, p in zip(d, f)])}")
    f = [f"r/p3.L20M{lm}-uu@{K}@{i}" for i in range(0, n, 8)]
    if L > 20 and all(os.path.exists(q) for q in f): o.append("over uu L20 " + ci([(x, json.load(open(p))["res"][0]["D"][0]) for x, p in zip(d, f)]))
    if os.path.exists(f"r/p3.mad-L16@{K}@0"):
        J = [json.load(open(f"r/p3.mad-L16@{K}@{i}")) for i in range(0, n, 16)]; q = min(range(len(J[0]["res"])), key=lambda q: sum(sum(j["res"][q]["D"]) for j in J)); B = [sum(J[i // 16]["res"][q]["D"][i % 16:i % 16 + 8]) / 8 for i in range(0, n, 8)]; o.insert(0, f"over exact L16 mad {ci(list(zip(d, B)))}")
    say(f"uu read K {K} L{L} 2^{lm}: " + "; ".join(o))
def ci(u): r = random.Random(1); f = lambda q: g(sum(a for a, _ in q), sum(b for _, b in q)); s = sorted(f([r.choice(u) for _ in u]) for _ in range(2000)); return f"{f(u):+.4f} [{s[50]:+.4f}, {s[1949]:+.4f}]"
def cover(ex):
    os.makedirs("cs", exist_ok=True); RS = "1 1.5 2 2.5 3 3.5 4 4.5 5 6".split(); pool = []
    for K in ("2", "2.5", "3", "4"): pool += [x[2] for x in json.load(open(f"pick.UU20.K{K}.json"))["final"]]
    for K in ("1", "1.5", "5", "6"): pool += top(f"c/L20_K{K}.txt", 3, 1)
    pool = [c for c in dict.fromkeys(pool) if all(ok(c, 20, K) for K in ("2", "4"))]; X = lambda K: " mask=1" if msk(K) else ""; R = range(32, 56)
    J = [(c, K, r) for K in RS for c in [""] + pool for r in R]; d = ex.map(ring, [("n8", K, 20, 32768, 556, 8 * r, "1", f"dd=1 n8={c}{X(K)}", f"cs/{c}.{'m' if X(K) else 'e'}@{K}@{8 * r}.1") if c else ("mad", K, 20, 32768, 556, 8 * r, "1", "dd=1", f"cs/mad@{K}@{8 * r}") for c, K, r in J]); T = {}
    for (c, K, r), v in zip(J, d): T[c, K] = T.get((c, K), 0) + v[0]
    G = {(c, K): g(T[c, K], T["", K]) for c in pool for K in RS}; best = {K: max(G[c, K] for c in pool) for K in RS}; ch = {}; say(f"uu cover: pool {len(pool)}; best at each rate over mad L20: " + "  ".join(f"K {K} {best[K]:+.4f}" for K in RS))
    for n in (1, 2, 3): o = min(itertools.combinations(pool, n), key=lambda s: sum(best[K] - max(G[c, K] for c in s) for K in RS)); ch[n] = o; say(f"uu {n} set(s): mean loss {sum(best[K] - max(G[c, K] for c in o) for K in RS) / len(RS):.4f}; " + "; ".join(f"{c} for K " + ",".join(K for K in RS if max(o, key=lambda z: G[z, K]) == c) for c in o))
    M = list(dict.fromkeys([c for n in ch for c in ch[n]] + [json.load(open(f"pick.UU20.K{K}.json"))["pick"] for K in ("2", "2.5", "3", "4")])); json.dump(dict(pool=pool, gain={f"{c}@{K}": v for (c, K), v in G.items()}, choice=ch, read=M), open("covuu.json", "w"), indent=0)
    for K in RS + ["2.125", "2.75"]:
        B = [x[0] for x in ex.map(ring, [("mad", K, 20, 32768, 3031, i, "1", "dd=1", f"c20/mad@{K}@{i}") for i in range(0, 512, 8)])]; o = []
        for c in M: D = [x[0] for x in ex.map(ring, [("n8", K, 20, 32768, 3031, i, "1", f"dd=1 n8={c}{X(K)}", f"c20/{c}.{'m' if X(K) else 'e'}@{K}@{i}.1") for i in range(0, 512, 8)])]; o.append(f"{c} {ci(list(zip(D, B)))}")
        say(f"uu cov K {K}{' masked' if msk(K) else ''}, over mad L20:\n    " + "\n    ".join(o))
    say("UUCOV DONE")
if __name__ == "__main__":
    with ThreadPoolExecutor(NP) as ex:
        if sys.argv[1] == "cover": cover(ex)
        else:
            L = int(sys.argv[1])
            for K in sys.argv[2:]: pickuu(ex, K, L); [readuu(ex, K, L, lm) for lm in ((18, 16) if L == 20 else (16, 18, 14, 15, 17))]
