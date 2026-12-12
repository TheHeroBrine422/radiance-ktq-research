#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""prune351.py [--apply] (w351 stage 0, box2) -- comment out (`#w351-pruned ` prefix, never delete) w323's gated backlog: every pending line of
/data/q27/w323/queue.txt whose @needs lists /data/q27/w345/GO_W323, except the FTR seed-spread arms (arm names s1-* / s2-*: T- / R- / E- / D- / CLN- / SW-
lines of those arms), plus the W349 P12attn1k lines (dropped by the brief) and W349-T-Rwide8b's gate on P12attn1k's partner file (removed, so Rwide8b still
starts). Pending = no queue/TAG.done or .fail. Under flock queue.edit.lock; backup queue.txt.bak351-prune. Without --apply: prints the lists only.
Lists -> /data/q27/w351/prune-{pruned,kept}.txt."""
import collections, fcntl, os, re, shutil, sys

W = "/data/q27/w323"; QF = f"{W}/queue.txt"; GATE = "/data/q27/w345/GO_W323"; OUT = "/data/q27/w351"
DROP349 = re.compile(r"^W349-[A-Z0-9]+-P12attn1k$")
KEEP_ARM = re.compile(r"^s[12]-")
apply = "--apply" in sys.argv


def arm(tag):
    p = tag.split("-", 1)
    return p[1] if len(p) == 2 else tag


with open(f"{W}/queue.edit.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    lines = open(QF).read().split("\n")
    pruned, kept, out = [], [], []
    for l in lines:
        if not l.strip() or l.startswith("#") or "\t" not in l: out.append(l); continue
        tag, cmd = l.split("\t", 1)
        pend = not (os.path.exists(f"{W}/queue/{tag}.done") or os.path.exists(f"{W}/queue/{tag}.fail"))
        if tag == "W349-T-Rwide8b" and "W349P12attn1k.partner" in cmd:
            cmd = cmd.replace(",/data/q27/w343/pair/W349P12attn1k.partner", "").replace("/data/q27/w343/pair/W349P12attn1k.partner,", "")
            l = f"{tag}\t{cmd}"; kept.append((tag, "gate on W349P12attn1k.partner removed"))
        if pend and DROP349.match(tag): out.append("#w351-pruned " + l); pruned.append(tag); continue
        if pend and GATE in cmd:
            if KEEP_ARM.match(arm(tag)): kept.append((tag, "seed spread")); out.append(l)
            else: out.append("#w351-pruned " + l); pruned.append(tag)
            continue
        out.append(l)
    fam = collections.Counter(re.sub(r"-.*", "", t) + ("-" + arm(t).split("-")[0] if "-" in arm(t) else "") for t in pruned)
    print(f"pruned {len(pruned)} lines:", dict(sorted(fam.items())))
    print(f"kept {len(kept)}:", ", ".join(f"{t} ({w})" for t, w in kept))
    if apply:
        shutil.copy(QF, f"{QF}.bak351-prune")
        open(f"{QF}.part351", "w").write("\n".join(out)); os.replace(f"{QF}.part351", QF)
        os.makedirs(OUT, exist_ok=True)
        open(f"{OUT}/prune-pruned.txt", "w").write("\n".join(pruned) + "\n")
        open(f"{OUT}/prune-kept.txt", "w").write("\n".join(f"{t}\t{w}" for t, w in kept) + "\n")
        print("applied; backup", f"{QF}.bak351-prune")
