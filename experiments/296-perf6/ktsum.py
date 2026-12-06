#!/usr/bin/env python3
"""w296 ktsum.py CSV -- a rocprofv3 kernel_trace.csv: per kernel (name prefix, grid) the dispatch count, median duration (end - start) and the
median gap from the previous dispatch's end to this one's start (consecutive dispatches on one queue), in us."""
import csv, re, statistics, sys
rows = sorted(csv.DictReader(open(sys.argv[1])), key=lambda r: int(r["Start_Timestamp"]))
g = {}; prev = None
for r in rows:
    s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
    n = re.sub(r"\(.*", "", r["Kernel_Name"])[:90]
    k = (n, r["Grid_Size_X"], r["Grid_Size_Y"], r["Workgroup_Size_X"], r.get("VGPR_Count"), r.get("Scratch_Size"))
    d = g.setdefault(k, {"dur": [], "gap": []}); d["dur"].append((e - s) / 1e3)
    if prev is not None: d["gap"].append((s - prev) / 1e3)
    prev = e
print("| kernel | grid x / y | wg | vgpr | scratch | n | dur us (median) | gap before (median) |\n|---|---|---|---|---|---|---|---|")
for k, d in sorted(g.items(), key=lambda x: -sum(x[1]["dur"])):
    if len(d["dur"]) < 3: continue
    print(f"| {k[0]} | {k[1]} / {k[2]} | {k[3]} | {k[4]} | {k[5]} | {len(d['dur'])} | {statistics.median(d['dur']):.1f} | "
          f"{statistics.median(d['gap']) if d['gap'] else 0:.1f} |")
