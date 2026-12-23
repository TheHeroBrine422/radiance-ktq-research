#!/usr/bin/env python3
"""i8q.py: what the int8 kernels' rounding costs the final n8 codes, and what a byte mask costs instead. L20, 8-tile rings, 48 fresh rings (seed 4711), 2^15 paths, 3 scales a form (each form takes its best scale).
e = values as they are; i = rounded to int8 and the encoder searches on the rounded values; m = h & FCFCFCFC (exact in int8). Paired with e and with mad L20."""
from paths490 import *
import random
os.makedirs("q", exist_ok=True); C = {"3": "2ec5c,0,0,4a138a,556a70a1,81a2f1", "4": "c2fe1,0,0,497fa0,499bba37,568005"}; X = {"e": "", "i": " i8=1", "m": " mask=1"}
def ci(a, b): r = random.Random(1); u = list(zip(a, b)); g = lambda q: -math.log(sum(x for x, _ in q) / sum(y for _, y in q), 4); s = sorted(g([r.choice(u) for _ in u]) for _ in range(2000)); return f"{g(u):+.4f} [{s[50]:+.4f}, {s[1949]:+.4f}]"
with ThreadPoolExecutor(NP) as ex:
    for K in ("4", "3"):
        R = {}
        for f in ("mad", "e", "i", "m"):
            d = list(ex.map(ring, [("mad" if f == "mad" else "n8", K, 20, 32768, 4711, 8 * r, ".98,1,1.02", "dd=1" + ("" if f == "mad" else f" n8={C[K]}{X[f]}"), f"q/{f}@{K}@{r}") for r in range(48)])); k = min(range(3), key=lambda q: sum(x[q] for x in d)); R[f] = [x[k] for x in d]
        say(f"int8 K {K}: over mad L20: " + "  ".join(f"{f} {ci(R[f], R['mad'])}" for f in "eim") + "; against e: " + "  ".join(f"{f} {ci(R[f], R['e'])}" for f in "im"))
say("I8Q DONE")
