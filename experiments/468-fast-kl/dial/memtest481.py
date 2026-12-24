#!/usr/bin/env python3
"""memtest481.py (box2, one card under its lock, ~10 s): how much can torch allocate, in 64 MB blocks up to 26 GB, and how many files does the process hold open?"""
import collections, os, resource, torch
nfd = lambda: collections.Counter(os.readlink(f"/proc/self/fd/{f}").split(":")[0][:20] for f in os.listdir("/proc/self/fd") if os.path.lexists(f"/proc/self/fd/{f}")); x = []; torch.zeros(1, device="cuda:0"); a = sum(nfd().values()); e = "reached 26 GB"
try:
    while len(x) < 416: x.append(torch.empty(64 << 20, dtype=torch.uint8, device="cuda:0"))
except torch.OutOfMemoryError as q: e = "FAILED: " + str(q)[:150]
got = len(x) * 64 / 1024
try: n = nfd(); n = f"{sum(n.values())} {n.most_common(2)}"
except OSError as q: n = f"cannot list them ({q.strerror})"
print(f"limit {resource.getrlimit(resource.RLIMIT_NOFILE)[0]}, PYTORCH_ALLOC_CONF {os.environ.get('PYTORCH_ALLOC_CONF', 'unset')}: {got:.1f} GB, open files {a} -> {n}; driver says free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB; {e}", flush=True)
