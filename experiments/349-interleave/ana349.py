#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana349.py (w349, box2) -- the pre-registered verdicts: ana343.py on pairs349.json (HL + 90 % doc-bootstrap CI, tails) -> /data/q27/w349/ana/ana.json, turn343.py
(per-assistant-turn slope on LC-A per-row reads) of each arm vs ctl8k and vs P12 -> ana/turn-<arm>-vs-<ref>.json, then per arm:
PASS iff LC-A vs ctl8k HL <= 1.10 with CI upper <= 1.3 AND F2-CX A vs ctl8k HL <= 1.00. Prints a table; missing reads are 'pending'.
--events ARM: also appends ARM's line to /data/q27/w349/events.log."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; A = "/data/q27/w349/ana"; ROWS = "/data/q27/w343/rows"
os.makedirs(A, exist_ok=True)
EV = sys.argv[sys.argv.index("--events") + 1] if "--events" in sys.argv else None      # --events ARM: also append ARM's verdict line to /data/q27/w349/events.log
subprocess.run([PY, os.path.join(HERE, "..", "343-ftr-long-context", "ana343.py"), os.path.join(HERE, "pairs349.json"), "--out", f"{A}/ana.json"],
               stdout=open(f"{A}/ana343.txt", "w"), stderr=subprocess.STDOUT)
R = {r["name"]: r for r in json.load(open(f"{A}/ana.json"))} if os.path.exists(f"{A}/ana.json") else {}
ARMS = ("Rrot", "Rwide", "Rwide8b", "P12s1001", "Rrots1001", "P12gdn1k", "P12attn1k")
for arm in ARMS:
    for ref in ("ctl8k", "P12"):
        a_, b_ = f"{ROWS}/{ref}-lcA.npz", f"{ROWS}/w349-{arm}-lcA.npz"; o = f"{A}/turn-{arm}-vs-{ref}.json"
        if os.path.exists(a_) and os.path.exists(b_) and not os.path.exists(o):
            r = subprocess.run([PY, os.path.join(HERE, "..", "343-ftr-long-context", "turn343.py"), a_, b_], capture_output=True, text=True)
            if r.returncode == 0: open(o, "w").write(r.stdout)
for arm in ARMS:
    d = R.get(f"{arm} vs ctl8k (decides)", {}).get("sets", {})
    lc, cx = d.get("lcA"), d.get("f2cxA")
    if not (lc and cx and "hl" in lc and "hl" in cx): print(f"{arm}: pending"); continue
    ok = lc["hl"] <= 1.10 and lc["ci"][1] <= 1.3 and cx["hl"] <= 1.00
    line = f"{arm}: {'PASS' if ok else 'FAIL'} -- vs ctl8k LC-A {lc['hl']:.4f} [{lc['ci'][0]:.4f}, {lc['ci'][1]:.4f}] ({lc['worse']}/{lc['docs']} worse), F2-CX A {cx['hl']:.4f} [{cx['ci'][0]:.4f}, {cx['ci'][1]:.4f}]"
    for ref in ("P12", "shipped", "Rrot (seed)", "P12s1001 (rotation at seed 1001)"):
        e = R.get(f"{arm} vs {ref}", {}).get("sets", {})
        if not e: continue
        line += f"; vs {ref}: " + ", ".join(f"{s} {e[s]['hl']:.4f} [{e[s]['ci'][0]:.4f}, {e[s]['ci'][1]:.4f}]" for s in ("f2cxA", "f2xcA", "lcA") if e.get(s) and "hl" in e[s])
    for ref in ("ctl8k", "P12"):
        o = f"{A}/turn-{arm}-vs-{ref}.json"
        if os.path.exists(o):
            t = json.loads(open(o).read()); line += f"; LC turn slope vs {ref} {t['slope_per_turn']:+.4f} [{t['slope_ci90'][0]:+.4f}, {t['slope_ci90'][1]:+.4f}]"
    print(line)
    if EV == arm:
        ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
        open("/data/q27/w349/events.log", "a").write(f"{ts} {line}\n")
