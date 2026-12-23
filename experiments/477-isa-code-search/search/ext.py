#!/usr/bin/env python3
"""ext.py L N < programs: the pure dot8 / dot4 codes (state read by the first op only), their weights extended at random to an L-bit window; N lines "name TAB program"."""
import sys, random, re
L, N = int(sys.argv[1]), int(sys.argv[2]); O = re.findall(r"X\((\w+),T", open("ops.h").read()); R = random.Random(5); P = []
for l in sys.stdin:
    if l[0] == "#": continue
    c = l.rstrip("\n").split("\t"); h, *st = c[-1].split("/"); s = [x.split(",") for x in st]
    if not O[int(s[0][0])].startswith("DOT") or s[0][1:4].count("1") != 1 or s[0][3] == "1" or any("1" in x[1:5] for x in s[1:]): continue
    us = 0 if s[0][1] == "1" else 1; hd = h.split(","); C = int(s[0][10 - us], 16)
    if hd[2] == "16": C = C >> 16; hd[2] = "0"
    P.append((c[-2], hd, s, us, C & 0xFFFF))
for i in range(N):
    n, hd, s, us, C = P[i % len(P)]; s = [list(x) for x in s]; hi = R.getrandbits(L - 16) << 16; s[0][10 - us] = f"{hi | C:x}"; print(n + "\t" + ",".join(hd) + "/" + "/".join(",".join(x) for x in s))
