#!/usr/bin/env python3
"""qed345.py (w345): edit w323's queue.txt under queue.edit.lock. Ops from argv:
  gate TAG PATH        add PATH to TAG's @needs (append @needs=PATH when it has none)
  del TAG              delete TAG's line
  ungate TAG PATH      drop PATH from TAG's @needs
  insert-before TAG FILE   insert FILE's lines before TAG's line
  append FILE          append FILE's lines at the end
Backup: queue.txt.bak345-<time>."""
import fcntl, os, sys, time, shutil
Q = "/data/q27/w323/queue.txt"; L = "/data/q27/w323/queue.edit.lock"
lk = open(L, "a"); fcntl.flock(lk, fcntl.LOCK_EX)
shutil.copy(Q, f"{Q}.bak345-{time.strftime('%H%M%S')}")
lines = open(Q).read().split("\n")
args = sys.argv[1:]
def find(tag):
    ix = [k for k, l in enumerate(lines) if l.split("\t", 1)[0] == tag]
    assert len(ix) == 1, (tag, ix); return ix[0]
while args:
    op = args.pop(0)
    if op in ("gate", "ungate"):
        tag, p = args.pop(0), args.pop(0); k = find(tag); t, cmd = lines[k].split("\t", 1); toks = cmd.split(" ")
        for j, x in enumerate(toks):
            if x.startswith("@needs="):
                ps = x[7:].split(",")
                ps = ps + [p] if op == "gate" else [q for q in ps if q != p]
                toks[j] = "@needs=" + ",".join(ps) if ps else ""; break
        else:
            if op == "gate": toks.insert(1 if toks and toks[0] == "@cpu" else 0, f"@needs={p}")
        lines[k] = t + "\t" + " ".join(x for x in toks if x != "")
    elif op == "del": k = find(args.pop(0)); del lines[k]
    elif op == "insert-before":
        k = find(args.pop(0)); new = [l for l in open(args.pop(0)).read().split("\n") if l.strip()]; lines[k:k] = new
    elif op == "append":
        new = [l for l in open(args.pop(0)).read().split("\n") if l.strip()]
        while lines and lines[-1] == "": lines.pop()
        lines += new + [""]
    else: raise SystemExit(f"bad op {op}")
open(Q + ".part345", "w").write("\n".join(lines)); os.replace(Q + ".part345", Q)
for l in lines:
    if "	" in l and "@cpu" in l.split("	",1)[1].split(" ") and not l.split("	",1)[1].startswith("@cpu "): print("WARNING @cpu not first:", l[:80])
print("ok", op)
