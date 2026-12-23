#!/usr/bin/env python3
"""k4pair.py: K 4, L20, byte mask, exact: the handed-off code c2fe1 against 2ec5c (the K 3 code, uu490's pick) on the same 48 fresh rings (seed 2024), each at its own best scale from rings 8 .. 31 of seed 556."""
from uu490 import *
F = {x[2]: x[1] for x in json.load(open("pick.UU20.K4.json"))["final"]}
with ThreadPoolExecutor(12) as ex:
    a = [x[0] for x in ex.map(ring, [("n8", "4", 20, 1 << 18, 2024, i, f"{F[KN['4']]:.5f}", f"dd=1 n8={KN['4']} mask=1", f"r/p3.L20M18-c2fe1m@4@{i}") for i in range(0, 384, 8)])]
    b, m, p = ([json.load(open(f"r/p3.L20M18-{c}@4@{i}"))["res"][0]["D"][0] for i in range(0, 384, 8)] for c in ("uu", "mad", "pkb"))
print("K 4 masked, seed 2024: 2ec5c over c2fe1", ci(list(zip(b, a)))); print("c2fe1 over mad L20", ci(list(zip(a, m))), " over pkb masked", ci(list(zip(a, p)))); print("K4PAIR DONE")
