#!/usr/bin/env python3
"""stage1.py NP CLASS KS [NA NB ND]: constants for the structures stage 0 liked. CLASS: L1 | L1s | L2 | L2s | L2d8 (files r/CLASS*.txt). Restartable: every step's output is a file r1/<class>_K<K>_<step>.
A: short climb of the best NA structures; B: three longer climbs for the best NB; C: exact K_eff (own scale) 256 then 1,024 tiles of seed 555; D: 12 long restarts for the best ND; E: exact again;
F: the best 12, 4,096 tiles of seed 777 (used for nothing else)."""
import sys, os, glob, re, subprocess
NP, CL, KS = sys.argv[1], sys.argv[2], sys.argv[3].split(","); NA, NB, ND = [int(x) for x in (sys.argv[4:7] + ["3000", "400", "30"][len(sys.argv[4:7]):])]
SLOW = re.compile(r"MULLO32|MULHI32|MULHII32")   # four issue slots each (measured); sin, log, exp, sqrt, rcp take one
os.makedirs("r1", exist_ok=True); B = os.environ.get("ISEARCH", "./isearch")
def run(mode, inp, out, *a):
    if not os.path.exists(out):
        with open(out + ".in", "w") as f: f.write("\n".join(inp) + "\n")
        subprocess.run([B, mode, f"np={NP}", *a], stdin=open(out + ".in"), stdout=open(out + ".part", "w"), check=True); os.rename(out + ".part", out)
    return [l.rstrip("\n").split("\t") for l in open(out) if l[0] != "#"]
def best(rows, key, name, n, per=1, rev=False):
    r, c = [], {}
    for x in sorted(rows, key=lambda x: float(x[key]), reverse=rev):
        s = x[name]
        if c.get(s, 0) < per: c[s] = c.get(s, 0) + 1; r.append(x)
        if len(r) >= n: break
    return r
for K in KS:
    P = f"r1/{CL}_K{K}_"; pk = {"1.5": "2", "2.5": "23", "3.5": "34", "5": "4"}.get(K, K); rows = []
    for f in sorted(glob.glob(f"r/{CL}_*.txt") + glob.glob(f"r/{CL}.txt") + (glob.glob("r/L1d8.txt") if CL == "L1" else [])):
        for l in open(f):
            if l[0] in pk: c = l.rstrip("\n").split("\t"); rows += [c] if not SLOW.search(c[2]) else []
    rows = run("s1climb", [f"{c[2]}\t{c[3]}" for c in best(rows, 1, 2, 60000)], P + "0", f"K={K}", "nh=400"); A = best(rows, 1, 2, NA)
    if CL.endswith("s"): A += [[c[0], c[1], c[2] + "~ab", ",".join(c[3].split("/")[0].split(",")[:7] + ["1"]) + "/" + c[3].split("/", 1)[1]] for c in A[:NA // 2]]   # the same with the partner state's byte (one v_perm for four weights)
    a = run("climb", [f"{c[2]}\t{c[3]}" for c in A], P + "A", f"K={K}", "it=250", "rs=1", "nx=6"); print(K, CL, "pool", len(rows), "structures climbed", len(A), "best score", min(float(x[0]) for x in a), flush=True)
    b = run("climb", [f"{c[2]}\t{c[3]}" for c in best(a, 0, 2, NB)], P + "B", f"K={K}", "it=1500", "rs=3", "nx=10", "top=2")
    pick = lambda rows, n, per: [f"{c[0]}\t{c[2]}\t{c[3]}" for c in best(rows, 0, 2, n, per)]
    c1 = run("keff", pick(a + b, 600, 3), P + "C1", f"K={K}", "nt=256", "own=1"); ex = lambda r, n, per: [f"{x[3]}\t{x[4]}\t{x[5]}" for x in best(r, 0, 4, n, per, True)]
    c2 = run("keff", ex(c1, 120, 2), P + "C2", f"K={K}", "nt=1024", "own=1", "first=1001000"); print(K, CL, "C2 best", c2[0][0], c2[0][4], flush=True)
    d = run("climb", [f"{x[4]}\t{x[5]}" for x in best(c2, 0, 4, ND, 1, True)], P + "D", f"K={K}", "it=4000", "rs=12", "nx=12", "top=3", "seed=7")
    e1 = run("keff", [f"{x[0]}\t{x[2]}\t{x[3]}" for x in best(d, 0, 2, 700, 24)], P + "E1", f"K={K}", "nt=256", "own=1", "first=1003000"); e2 = run("keff", ex(c2, 20, 1) + ex(e1, 120, 6), P + "E2", f"K={K}", "nt=1024", "own=1", "first=1004000")
    f = run("keff", ex(e2, 16, 2), P + "F", f"K={K}", "nt=4096", "own=1", "seed=777", "first=0"); print(f"== K {K} class {CL}: confirmed"); [print("  ", x[0], "se", x[1], x[4], x[5]) for x in f[:8]]; sys.stdout.flush()
print("STAGE1 DONE", CL)
