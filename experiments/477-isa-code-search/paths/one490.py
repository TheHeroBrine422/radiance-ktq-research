#!/usr/bin/env python3
"""one490.py K..: L20 with every tile its own ring (no chained tiles: the chain is what costs memory traffic) against 8-tile rings, exact search, on part 3's 384 tiles (seed 2024): mad, pkb, n8. Restartable; NP threads."""
from paths490 import *
import random
os.makedirs("r1", exist_ok=True); PK = dict(PKB); PK[("2", 20)] = "13 " + json.load(open("w484-pick.L20.K2.json"))["pick"][1] if os.path.exists("w484-pick.L20.K2.json") else "13 cd521f53"
def tiles(job):
    b, K, L, rel, first, extra, out = job
    if not os.path.exists(out):
        p = subprocess.run(["./lb_" + b, "enc=chain", "R=128", "D=128", f"rel={rel}", "nt=8", f"K={K}", f"L={L}", "M=262144", "seed=2024", f"first={first}", "stream=256", f"out={out}", "dd=1"] + extra.split(), capture_output=True, text=True)
        if p.returncode: say("FAILED", out, p.stderr[-200:]); raise SystemExit(1)
    j = json.load(open(out)); assert j["nomatch"] == 0, out; return sum(j["res"][0]["D"]) / 8
def ci(a, b): r = random.Random(1); u = list(zip(a, b)); g = lambda q: -math.log(sum(x for x, _ in q) / sum(y for _, y in q), 4); s = sorted(g([r.choice(u) for _ in u]) for _ in range(2000)); return f"{g(u):+.4f} [{s[50]:+.4f}, {s[1949]:+.4f}]"
with ThreadPoolExecutor(NP) as ex:
    for K in sys.argv[1:]:
        P = json.load(open(f"pick.L20.K{K}.json")); m = " mask=1" if K == "4" else ""; arms = {"mad": ("mad", "1", ""), "pkb": ("13", "1", "A=" + PK[K, 20].split()[1] + m), "n8": ("n8", f"{P['rel']:.5f}", "n8=" + P["pick"])}
        l16 = [];
        for i in range(0, 384, 8): j = json.load(open(f"r/p3.mad-L16@{K}@{i // 16 * 16}")); l16.append(j)
        rel = max(range(len(l16[0]["res"])), key=lambda q: -sum(sum(j["res"][q]["D"]) for j in l16)); B = [sum(l16[n]["res"][rel]["D"][i % 16:i % 16 + 8]) / 8 for n, i in enumerate(range(0, 384, 8))]
        for a, (b, r, x) in arms.items():
            d = list(ex.map(tiles, [(b, K, 20, r, i, x, f"r1/{a}@{K}@{i}") for i in range(0, 384, 8)])); f = [f"r/p3.L20M18-{a}@{K}@{i}" for i in range(0, 384, 8)]; e = [json.load(open(p))["res"][0]["D"][0] for p in f] if all(map(os.path.exists, f)) else None
            say(f"one-tile rings K {K} L20 {a}: over exact L16 mad {ci(d, B)}" + (f"; 8-tile rings {ci(e, B)}; the chain is worth {ci(e, d)}" if e else ""))
