#!/usr/bin/env python3
"""shrink463.py TRACEDIR... -- cut k_kernel_trace.csv.xz (in place) to the dispatches from 50 ms before the client's window to its end and to the columns
trace463.py / arskew463.py read. Run with python3 -I."""
import csv, json, lzma, sys

KEEP = ["Kind", "Agent_Id", "Start_Timestamp", "End_Timestamp", "Kernel_Name", "Dispatch_Id"] + [f"{a}_Size_{x}" for a in ("Grid", "Workgroup") for x in "XYZ"]
for d in sys.argv[1:]:
    row = json.loads(open(f"{d}/rows.jsonl").readline())
    n0, na, nb = row["ns"]
    lo, hi = (n0, n0 + int(row["ttft_s"] * 1e9)) if row["cell"].startswith("pf") else (na, nb)
    with lzma.open(f"{d}/k_kernel_trace.csv.xz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if r["Kind"] == "KERNEL_DISPATCH" and lo - 50_000_000 <= int(r["Start_Timestamp"]) < hi]
    with lzma.open(f"{d}/k_kernel_trace.csv.xz", "wt") as f:
        w = csv.DictWriter(f, KEEP, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
