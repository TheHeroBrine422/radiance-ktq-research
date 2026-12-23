#!/usr/bin/env python3
"""paths490.py (thor, /data/work/w490/paths): n8 at L20 / L22 / L24 against the number of paths, in w484's simulator and on its tiles (part3.py), so every number pairs with its mad and pkb tables. Restartable: every ring is a file.
Rule fixed before any run (12-22 7:10 PM CT):
  candidates: climb.sh's constants of the plain form (fast score): the best 48 by score (at most 20 of one sign form and 2 of one restart) of that window and rate; at L22 / L24 also the L20 pick of the rate.
  pick (seed 556 only, 8-tile rings, 2^16 paths; equal states merged at L20 only, as in part3.py): 2 rings each -> 16 -> 8 rings -> 5 -> 24 other rings, each at 3 scales (.98, 1, 1.02 of the usual normalised scale) -> the best; its scale by the parabola.
  read (seed 2024): 2^14 .. 2^18 paths, 768 tiles up to 2^16, 384 above, merged; one scale for all path counts.
  12-22 7:10 PM CT, before any ring was run: the constants of the confirmed L20 table join the candidates, and at L20 always reach the 24-ring stage; a code that subtracts a byte is read there but cannot be the pick.
  control: mad and pkb at the same three scales on the pick's 24 rings (their part-3 reads use scale 1)."""
import subprocess, json, os, sys, math, time
from concurrent.futures import ThreadPoolExecutor
TAG = os.environ.get("TAG", ""); LS = [int(x) for x in os.environ.get("LS", "22,24" if TAG else "20,22,24").split(",")]   # LS=20: only that window
NP = int(os.environ.get("NP", "22")); PKB = {("2.5", 20): "13 cd521f53", ("3", 20): "13 9b267725", ("4", 20): "13 932a6929"}
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def ring(job):
    b, K, L, M, seed, first, rel, extra, out = job
    if not os.path.exists(out):
        c = ["./lb_" + b, "enc=chain", "R=128", "D=128", f"rel={rel}", "nt=1", f"K={K}", f"L={L}", f"M={M}", f"seed={seed}", f"first={first}", "stream=2048", f"out={out}"] + extra.split()
        for k in range(2):
            p = subprocess.run(c, capture_output=True, text=True)
            if p.returncode == 0 and os.path.exists(out): break
        else: say("FAILED", " ".join(c), p.stderr[-200:]); raise SystemExit(1)
    j = json.load(open(out)); assert j["nomatch"] == 0, out
    return [r["D"][0] for r in j["res"]]
def code(p):
    """program text -> lb490's n8= argument: nibble weights, state signed, weights signed, A, B[, D]. The reversed-read flag is ignored: it only mirrors the ring (kernel/rev_test.cpp)"""
    s = p.split("/"); h = s[0].split(","); assert h[1:3] + h[4:6] == ["0", "0", "15", "0"], p; a, b = s[1].split(","), s[2].split(","); op = int(a[0]); assert op in (63, 64, 65) and b[0] == "28", p
    u, c = (0, 1) if a[1] == "1" else (1, 0); sg = {63: (0, 0), 64: (1, 1), 65: (0, 1)}[op]; assert b[1] == "0" or b[2] == "0", p; A = b[9] if b[1] == "0" else b[10]
    return f"{a[9 + c]},{sg[u]},{sg[c]},{A},{b[11]}" + (f",{int(a[11], 16) & 0xFFFFFF:x}" if a[11] != "0" else "")
# the codes of the confirmed L20 table (seeds 5550 / 2490, exact search), read plainly. K 2 and 2.5: they summed three bytes; here all four. The last one of K 2 subtracts byte 3 (kept to see what that is worth, never the pick)
OLD = {"3": ["2ec5c,0,0,4a138a,556a70a1,81a2f1", "67504,0,1,7c7b9f,20302,150000"], "4": ["c2fe1,0,0,497fa0,499bba37,568005", "d3ed3,0,0,497fa0,aababa75,448009"], "2.5": ["dbcd4,1,1,363525,a326bb46,3c6f5d", "d5914,1,1,363525,9324ad6b,e0004"],
       "2": ["f737c,1,1,98e335,d1002201,efcdcb", "f737c,1,1,98e335,d3002201,efcdcb"]}; NEGB = {"2": "f11bc,1,1,363525,5847d756,b40004,ff000000"}
def cands(K, L):
    r = []; n = {}
    for l in sorted(open(f"c/L{L}_K{K}.txt"), key=lambda l: float(l.split("\t")[0])):
        t = l.rstrip("\n").split("\t"); c = code(t[-1]); f = "".join(c.split(",")[1:3]); g = f + "r" + t[1] + t[2]
        if c in r or n.get(f, 0) >= 20 or n.get(g, 0) >= 2: continue
        n[f] = n.get(f, 0) + 1; n[g] = n.get(g, 0) + 1; r.append(c)
        if len(r) == 48: break
    r += [c for c in OLD.get(K, []) if c not in r]
    if L > 20 and os.path.exists(f"pick.L20.K{K}.json"): r.append(json.load(open(f"pick.L20.K{K}.json"))["pick"])
    if L > 20:   # added after K 3 was read (its L24 constants search was weak): the 3 best L20 codes with every weight for the sixth nibble
        for x in json.load(open(f"pick.L20.K{K}.json"))["final"][:3]: c = x[2].split(","); r += [",".join([f"{int(c[0], 16) & 0xFFFFF | n << 20:x}"] + c[1:]) for n in range(1, 16)]
    return r
def stage(ex, cs, K, L, a, b, rel="1", form="n8", key="n8="):
    dd = "dd=1" if L == 20 else "dd=0"; J = [(form, K, L, 65536, 556, 8 * r, rel, f"{dd} {key}{c}", f"sel/{L}.{form}.{c}@{K}@{r}.{rel}") for c in cs for r in range(a, b)]; d = list(ex.map(ring, J)); n = b - a; m = len(d[0])
    return {c: [sum(x[k] for x in d[i * n:(i + 1) * n]) / n for k in range(m)] for i, c in enumerate(cs)}
REL = (.98, 1., 1.02)
def para(e): u = (e[0] - e[2]) / 2 / (e[0] - 2 * e[1] + e[2]); u = min(1.5, max(-1.5, u)); return 1 + .02 * u, e[1] - (e[0] - e[2]) * u / 4   # best scale, error there
def pick(ex, K, L):
    fn = f"pick.L{L}.K{K}{TAG}.json"
    if os.path.exists(fn): return json.load(open(fn))
    cs = cands(K, L); a = stage(ex, cs, K, L, 0, 2); k1 = sorted(cs, key=lambda c: a[c][0])[:16]; b = stage(ex, k1, K, L, 0, 8); k2 = sorted(k1, key=lambda c: b[c][0])[:5]; k2 += [c for c in OLD.get(K, []) + [NEGB.get(K)] if L == 20 and c and c not in k2]; c = stage(ex, k2, K, L, 8, 32, ".98,1,1.02")
    al = sorted((para(e)[1], para(e)[0], x) for x, e in c.items()); r = [x for x in al if not x[2].endswith(",ff000000")]; ref = {}
    for form, v in (("mad", ""),) + ((("13", PKB[K, L].split()[1]),) if (K, L) in PKB else ()): e = stage(ex, [v], K, L, 8, 32, ".98,1,1.02", form, "A=" if v else "MA=d0474b")[v]; ref[form] = [e[1], *para(e)]
    rec = dict(pick=r[0][2], rel=r[0][1], final=r, all=al, ref=ref, a=sorted((v[0], c) for c, v in a.items()), b=sorted((v[0], c) for c, v in b.items())); json.dump(rec, open(fn + ".part", "w"), indent=0); os.rename(fn + ".part", fn)
    [say(f"  {x} rel {b:.4f} over mad {-math.log(a / ref['mad'][0], 4):+.4f}" + (' (confirmed table)' if x in OLD.get(K, []) else ' (one byte subtracted)' if x.endswith(',ff000000') else '')) for a, b, x in al]; say(f"pick K {K} L {L}: {r[0][2]} rel {r[0][1]:.4f}; over mad (its scale 1) {-math.log(r[0][0] / ref['mad'][0], 4):+.4f}; gain of a refitted scale: " + " ".join(f"{f} {-math.log(e[2] / e[0], 4):+.4f} (x{e[1]:.4f})" for f, e in ref.items())); return rec
def read(ex, K, L, lm):
    P = pick(ex, K, L); arm = "n8" + ("x" if TAG and L > 20 else ""); J = [("n8", K, L, 1 << lm, 2024, i, f"{P['rel']:.5f}", f"dd=1 n8={P['pick']}", f"r/p3.L{L}M{lm}-{arm}@{K}@{i}") for i in range(0, 768 if lm <= 16 else 384, 8)]
    d = [x[0] for x in ex.map(ring, J)]; q = [json.load(open(f"r/p3.L{L}M{lm}-mad@{K}@{i}"))["res"][0]["D"][0] for i in range(0, 8 * len(d), 8) if os.path.exists(f"r/p3.L{L}M{lm}-mad@{K}@{i}")]
    say(f"read K {K} L{L} 2^{lm}: K_eff {-math.log(sum(d) / len(d), 4):.4f}" + (f", over mad same window and paths {-math.log(sum(d) / sum(q), 4):+.4f}" if len(q) == len(d) else ""))
if __name__ == "__main__":
    os.makedirs("sel", exist_ok=True)
    with ThreadPoolExecutor(NP) as ex:
        for K in (sys.argv[1:] or ["3", "2.5", "2", "4"]):
            for L in LS:   # TAG=x: K 3 again with the extended candidates
                while not os.path.exists(f"c/L{L}_K{K}.txt"): time.sleep(20)
                pick(ex, K, L)
            for lm in (14, 15, 16, 17, 18):
                for L in LS: read(ex, K, L, lm)
            say(f"PATHS K {K} L {LS} complete")
