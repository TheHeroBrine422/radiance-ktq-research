#!/usr/bin/env python3
"""arskew463.py TRACEDIR... -- the all-reduce-fused kernels split into "waiting for the other rank" and "both ranks ready": call i of a kernel on rank 0
is paired with call i on rank 1; ready = max(start, previous dispatch's end) on that agent; both-ready part = end - later ready. Run with python3 -I."""
import collections, csv, json, lzma, re, sys

for d in sys.argv[1:]:
    row = json.loads(open(f"{d}/rows.jsonl").readline())
    n0, na, nb = row["ns"]
    lo, hi, steps = (n0, n0 + int(row["ttft_s"] * 1e9), 1) if row["cell"].startswith("pf") else (na, nb, row["steps"])
    ag = collections.defaultdict(list)
    with lzma.open(f"{d}/k_kernel_trace.csv.xz", "rt") as f:
        for r in csv.DictReader(f):
            ag[r["Agent_Id"]].append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
    calls = []
    for a in sorted(ag):
        last, m = 0, collections.defaultdict(list)
        for s, e, nm in sorted(ag[a]):
            ready = max(s, last)
            last = max(last, e)
            if lo <= s < hi and re.match(r"(void )?(\(anonymous namespace\)::)?(ar_|r4d_ar|mtp_ar)|.*_exchange", nm):
                m[nm].append((ready, max(e, ready)))
        calls.append(m)
    tot = wait = both = 0.0
    for nm, c0 in calls[0].items():
        for (r0, e0), (r1, e1) in zip(c0, calls[1].get(nm, [])):
            later = max(r0, r1)
            own = ((e0 - r0) + (e1 - r1)) / 2
            b = (max(0, e0 - later) + max(0, e1 - later)) / 2
            tot += own
            both += b
            wait += own - b
    print(f"{d.rstrip('/').split('/')[-1]}: all-reduce-fused kernels {tot / steps / 1e6:.3f} ms/step = {wait / steps / 1e6:.3f} waiting for the peer + {both / steps / 1e6:.3f} with both ranks ready")
