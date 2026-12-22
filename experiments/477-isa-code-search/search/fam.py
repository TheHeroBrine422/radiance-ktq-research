#!/usr/bin/env python3
"""fam.py NP NAME K INPUT [L=16 na=1500 nb=150 nd=24 itb=2500 nx=..]: one family, many starting constants (INPUT: lines ... name TAB program, best first). Like stage1.py without the cap per structure:
A short climb of na starts; B the best nb twice, longer; C exact K_eff 256 / 1,024 tiles; D the best nd, 8 restarts from their constants; E exact; F the best 12 on 4,096 fresh tiles (seed 777)."""
import sys, os, subprocess
NP, NAME, K, INP = sys.argv[1:5]; o = dict(a.split("=") for a in sys.argv[5:]); L = o.get("L", "16"); na, nb, nd, itb = [int(o.get(k, d)) for k, d in (("na", 1500), ("nb", 150), ("nd", 24), ("itb", 2500))]; big = L != "16"
nxa, nxb = ("6", "10") if not big else ("4", "6"); te = [256, 1024, 4096] if not big else [32, 128, int(o.get("tf", 512))]; B = os.environ.get("ISEARCH", "./isearch_climb"); os.makedirs("fam", exist_ok=True); P = f"fam/{NAME}_L{L}_K{K}_"
def run(mode, inp, out, *a):
    out = P + out
    if not os.path.exists(out):
        with open(out + ".in", "w") as f: f.write("\n".join(inp) + "\n")
        subprocess.run([B, mode, f"np={NP}", f"K={K}", f"L={L}", *a], stdin=open(out + ".in"), stdout=open(out + ".part", "w"), check=True); os.rename(out + ".part", out)
    return [l.rstrip("\n").split("\t") for l in open(out) if l[0] != "#"]
def top(rows, key, n, rev=False):
    r, seen = [], set()
    for x in sorted(rows, key=lambda x: float(x[key]), reverse=rev):
        if x[-1] not in seen: seen.add(x[-1]); r.append(x)
        if len(r) >= n: break
    return r
st = [l.rstrip("\n").split("\t") for l in open(INP) if l[0] != "#"][:na]; ln = lambda rows: ["\t".join(x[-2:]) for x in rows]
a = run("climb", ln(st), "A", "it=200", "rs=1", "nx=" + nxa); b = run("climb", ln(top(a, 0, nb)), "B", f"it={itb}", "rs=2", "rd=1", "nx=" + nxb, "top=2")
c = run("keff", ln(top(a + b, 0, 300 if not big else 60)), "C1", f"nt={te[0]}", "own=1"); c2 = run("keff", ln(top(c, 0, 60 if not big else 20, True)), "C2", f"nt={te[1]}", "own=1", "first=1001000"); print(NAME, "L", L, "K", K, "C2 best", c2[0][0], c2[0][-2], flush=True)
d = run("climb", ln(top(c2, 0, nd, True)), "D", f"it={itb}", "rs=8", "rd=1", "nx=" + nxb, "top=2", "seed=11"); e = run("keff", ln(top(d, 0, 300 if not big else 40)), "E1", f"nt={te[0]}", "own=1", "first=1003000"); e2 = run("keff", ln(top(e, 0, 50 if not big else 12, True) + top(c2, 0, 10 if not big else 4, True)), "E2", f"nt={te[1]}", "own=1", "first=1004000")
f = run("keff", ln(top(e2, 0, 12 if not big else 6, True)), "F", f"nt={te[2]}", "own=1", "seed=777", "first=0"); print(f"== {NAME} L {L} K {K}: confirmed"); [print("  ", x[0], "se", x[1], x[-2], x[-1]) for x in f[:6]]; print("FAMDONE", NAME, L, K, flush=True)
