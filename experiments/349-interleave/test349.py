#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test349.py (w349, CPU) -- qad349.rotate_plan on data181.plan with synthetic documents: every stream's windows kept, in order, K different streams per
optimizer step, round-robin rotation, identity for one stream, the host-RAM guard (a new document waits; a stream inside a document never does)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad181"))
import data181 as D                # noqa: E402
import importlib.util              # noqa: E402

# rotate_plan / state_bytes_model are pure python: load them without the trainer chain (no torch / model needed)
src = open(os.path.join(HERE, "qad349.py")).read()
ns = {}
start = src.index("GIB = 2 ** 30"); end = src.index("class Trainer(")
exec("import json, os\n" + src[start:end], ns)
rotate_plan = ns["rotate_plan"]


def windows_by_stream(steps):
    V = len(steps[0]); return [[st[s] for st in steps if st[s]] for s in range(V)]


def check(items, order, V, Qn, K, budget=0, kv=1, gdn=0):
    base = D.plan(items, order, V, Qn)
    new, summ, model = rotate_plan(base, items, K, budget, kv, gdn)
    assert windows_by_stream(new) == windows_by_stream(base), "windows lost / reordered"
    for st in new:
        n = sum(1 for x in st if x); assert 1 <= n <= K, n
    return base, new, summ, model


rng = np.random.default_rng(0)
items = [(0, i, int(n), int(n) // 2) for i, n in enumerate(rng.integers(300, 32000, 200))]
order = rng.permutation(len(items))

# 1. one stream, K 1: identity (P12's plan)
b, n_, s_, _ = check(items, order, 1, 12288, 1)
assert n_ == b, "V 1 K 1 must be the plan itself"

# 2. R-rot: N 8, K 1 -> one window a step, streams 0..7 in turn while all have windows
b, n_, s_, _ = check(items, order, 8, 12288, 1)
sids = [next(s for s, x in enumerate(st) if x) for st in n_]
assert sids[:24] == list(range(8)) * 3, sids[:24]
assert len(n_) == sum(1 for st in b for x in st if x)
# same positions per step as a 1 x 12288 window (except document tails / stream ends)
pos = [sum(bb - aa for x in st for (_, aa, bb) in x) for st in n_]
assert np.median(pos) == 12288, np.median(pos)

# 3. R-wide: N 8, K 4 -> 4 different streams a step, alternating halves
b, n_, s_, _ = check(items, order, 8, 12288, 4)
first = [[s for s, x in enumerate(st) if x] for st in n_[:4]]
assert first == [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]], first

# 4. K = N with --rotate: the plain V-stream plan step for step (while every stream has windows)
b, n_, s_, _ = check(items, order, 8, 12288, 8)
full = next(p for p, st in enumerate(b) if not all(st))
assert n_[:full] == b[:full]

# 5. host guard: long documents, a tight budget -> new documents wait, the modelled parked total stays within budget (no forced step here)
long_items = [(0, i, 60000, 30000) for i in range(16)]
kv, gdn = 65536, 154 * 2**20
bud = 3 * (gdn + kv * 60000)                 # ~ room for 3 deep states
b, n_, s_, model = check(long_items, np.arange(16), 8, 8192, 1, budget=bud, kv=kv, gdn=gdn)
assert s_["waits"] > 0 and max(model) <= bud, (s_, max(model) / 2**30)
print("guard:", {k: s_[k] for k in ("opt_steps", "waits", "forced", "peak_reserved_gib", "budget_gib")})
# without a budget the same plan holds up to 8 deep states
_, _, s2, m2 = check(long_items, np.arange(16), 8, 8192, 1, budget=0, kv=kv, gdn=gdn)
assert max(m2) > bud and s2["waits"] == 0
print("no cap peak GiB:", round(s2["peak_reserved_gib"], 2))
print("test349: all passed")
