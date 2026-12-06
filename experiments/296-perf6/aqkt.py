#!/usr/bin/env python3
"""w296 aqkt.py DIR -- rocprofv3 kernel-trace csv under DIR: consecutive launches of one kernel name as one segment (test_aq --bench
runs each site's launches in a row, in its order: empty, rms3res, rms2res, rms3, silu1): count, mean / median duration (us), and the
mean start-to-start interval"""
import sys, csv, glob, statistics as st
rows = []
for f in glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True):
    rows += list(csv.DictReader(open(f)))
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
segs = []
for r in rows:
    n = r["Kernel_Name"].split("(")[0].split("<")[0].replace("void ", "")
    if not segs or segs[-1][0] != n:
        segs.append((n, []))
    segs[-1][1].append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
for n, v in segs:
    d = [(e - s) / 1e3 for s, e in v[50:]] or [(e - s) / 1e3 for s, e in v]
    gap = [(v[i + 1][0] - v[i][0]) / 1e3 for i in range(50, len(v) - 1)]
    print(f"{n[:40]:40s} n {len(v):5d} dur mean {st.mean(d):7.3f} median {st.median(d):7.3f} us; start-to-start {st.mean(gap) if gap else 0:7.3f} us")
