#!/usr/bin/env python3
"""trace463.py TRACEDIR [--json OUT] [--top N] -- per-kernel SERIALISED time of one trace463.sh run inside the client's window (rows.jsonl: decode =
[all streams answering, first stream done], prefill = [request sent, first token]). A dispatch's own time = end - max(start, latest end of the earlier
dispatches on that agent) (chained launches wait on their predecessor inside their traced duration; method of w322 chainsum.py). Both agents (TP2
ranks) are reported; an all-reduce kernel's own time includes waiting for the peer. gap = window - busy (host, launch and copy time, plus tracing).
Run with python3 -I."""
import collections, csv, glob, json, lzma, re, sys

d = sys.argv[1]
opt = lambda k, v: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else v


def short(nm):
    nm = re.sub(r"^void |\(anonymous namespace\)::", "", nm)
    depth = 0
    for j, ch in enumerate(nm):
        depth += (ch == "<") - (ch == ">")
        if ch == "(" and depth == 0 and j:
            nm = nm[:j]
            break
    return nm.replace(" ", "")


def find(pat):
    f = sorted(glob.glob(f"{d}/**/{pat}*", recursive=True))
    return f[0] if f else None


rows = []
with lzma.open(find("k_kernel_trace.csv"), "rt") as f:
    for r in csv.DictReader(f):
        if r["Kind"] == "KERNEL_DISPATCH":
            blocks = 1
            for ax in "XYZ":
                g, w = int(r["Grid_Size_" + ax]), int(r["Workgroup_Size_" + ax])
                blocks *= max(1, (g + w - 1) // w)
            rows.append((r["Agent_Id"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), short(r["Kernel_Name"]), blocks, int(r["Dispatch_Id"])))
rows.sort(key=lambda r: (r[0], r[1], r[2]))
counters = collections.defaultdict(dict)
cf = find("k_counter_collection.csv")
if cf:
    with lzma.open(cf, "rt") as f:
        for r in csv.DictReader(f):
            counters[int(r["Dispatch_Id"])][r["Counter_Name"]] = float(r["Counter_Value"])

out = []
for line in open(f"{d}/rows.jsonl"):
    row = json.loads(line)
    n0, na, nb = row["ns"]
    if row["cell"].startswith("pf"):
        lo, hi, steps = n0, n0 + int(row["ttft_s"] * 1e9), 1
    else:
        lo, hi, steps = na, nb, row["steps"]
    for agent in sorted({r[0] for r in rows}):
        win = [r for r in rows if r[0] == agent and r[1] >= lo and r[1] < hi]
        if not win:
            continue
        own = collections.defaultdict(lambda: collections.defaultdict(float))
        last, busy = lo, 0
        for _, s, e, nm, bl, did in win:
            o = max(0, e - max(s, last))
            last = max(last, e)
            busy += o
            k = own[nm]
            k["calls"] += 1
            k["own_ms"] += o / 1e6
            k["dur_ms"] += (e - s) / 1e6
            k["blocks"] += bl
            for c, v in counters.get(did, {}).items():
                k[c] += v
        wall = (hi - lo) / 1e6
        out.append({"cell": row["cell"], "agent": agent, "steps": steps, "wall_ms": wall, "busy_ms": busy / 1e6, "dispatches": len(win),
                    "kernels": {k: dict(v) for k, v in own.items()}})

if "--json" in sys.argv:
    json.dump(out, open(opt("--json", ""), "w"))
for o in out:
    s = o["steps"]
    print(f"\n{d} {o['cell']} {o['agent']}: {s} steps, {o['wall_ms'] / s:.3f} ms/step wall, busy {o['busy_ms'] / s:.3f}, gap {(o['wall_ms'] - o['busy_ms']) / s:.3f}, {o['dispatches'] / s:.0f} dispatches/step")
    for nm, k in sorted(o["kernels"].items(), key=lambda kv: -kv[1]["own_ms"])[:int(opt("--top", "45"))]:
        print(f"  {k['calls'] / s:8.1f} calls {k['own_ms'] / s:8.3f} ms {100 * k['own_ms'] / o['busy_ms']:5.1f}%  {nm[:150]}")
