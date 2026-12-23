#!/usr/bin/env python3
"""cands.py L NEXT GF2LIST FILES.. : candidates for gx at window L: mad, pkb mask-free, GF2 tables, the finalists as they are (state shift 0), and NEXT random extensions of the pure dot codes. FILES in order of trust."""
import sys, subprocess
L, nx, gf = sys.argv[1], sys.argv[2], sys.argv[3]; seen = set(); pure = []; out = ["mad\t2,0,0,0,15,0,0,0/28,1,0,0,0,0,2,2,2,0,d0474b,2545f491/9,3,0,0,0,0,2,2,2,0,3f3f3f3f,0", "pkb\t1,0,0,0,15,0,5,0/88,0,1,2,0,0,2,0,0,cd521f53,0,0"] + [l.rstrip("\n") for l in open(gf)]
for f in sys.argv[4:]:
    n = 0
    for l in open(f):
        if l[0] == "#": continue
        c = l.rstrip("\n").split("\t"); p = c[-1]; h = p.split("/")[0].split(",")
        if "R" in f and 0 or p in seen: continue
        k = "/".join(p.split("/")[1:])
        if k in seen: continue      # the same steps with another byte sign: same table up to its sign or offset
        seen |= {p, k}; n += 1
        if n > 14: break
        pure.append(c[-2] + "\t" + p)
        if h[2] == "0": out.append(c[-2] + "\t" + p)
r = subprocess.run([sys.executable, "ext.py", L, nx], input="\n".join(pure) + "\n", text=True, capture_output=True, cwd=__file__.rsplit("/", 2)[0] + "/search"); assert r.returncode == 0, r.stderr
print("\n".join(out)); print(r.stdout, end="")
