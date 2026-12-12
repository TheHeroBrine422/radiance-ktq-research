#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test351.py (w351, CPU, no torch needed) -- the pre-registered decision functions: plan351.decide (batch axis from B_noise, RULES.md stage 3) and
qad351.abort_check (the chat-monitor abort, stage 2). Run: python3 test351.py"""
import math, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.modules.setdefault("torch", types.SimpleNamespace(no_grad=lambda: (lambda f: f)))
fake349 = types.ModuleType("qad349"); fake349.Q = types.SimpleNamespace(parser=lambda: None); fake349.Trainer = object; sys.modules["qad349"] = fake349
import plan351, qad351  # noqa: E402

u = 10000.0
cases = [  # (B, lo, kmax) -> K
    ((float("inf"), 5e4, 8), [1, 2, 4]),            # |G|^2 <= 0 -> B infinite
    ((float("nan"), 5e4, 8), [1, 2, 4]),
    ((3e5, -1e5, 8), [1, 2, 4]),                      # CI lower bound negative
    ((3e5, 1.9e4, 8), [1, 2, 4]),                     # CI lower < 2u
    ((3e5, 1e5, 8), [1, 4, 8]),                       # B = 30 windows > 8 -> {1, 4, 8}
    ((3e5, 1e5, 4), [1, 2, 4]),                       # K_max 4 -> {1, 2, 4}
    ((8e4, 3e4, 8), [1, 2, 8]),                       # Kb 8, Kq round(2) = 2
    ((6e4, 3e4, 8), [1, 2, 6]),                       # Kb 6, Kq max(2, round(1.5)) = 2
    ((2.5e4, 2.1e4, 8), [1, 2, 4]),                   # Kb round(2.5) = 2, Kq 2 -> collide -> {1, 2, 4}
    ((1.6e5, 5e4, 16), [1, 4, 16]),                   # Kb 16, Kq 4
]
for (B, lo, km), want in cases:
    K, note = plan351.decide(B, lo, u, km)
    assert K == want, (B, lo, km, K, want, note)
    assert K[0] == 1 and len(set(K)) == 3 and K == sorted(K), K
print(f"plan351.decide: {len(cases)} cases ok")

ac = qad351.abort_check
assert ac([], 2.0, 2) == (False, [])
assert ac([(0, 0.1), (50, 0.25)], 2.0, 2)[0] is False                         # one monitor >= 2 is not enough
assert ac([(0, 0.1), (50, 0.25), (100, 0.21)], 2.0, 2)[0] is True
assert ac([(0, 0.1), (50, 0.25), (100, 0.15), (150, 0.25)], 2.0, 2)[0] is False  # R-rot-like spike, recovered: not consecutive
assert ac([(0, 0.1), (50, 0.25), (50, 0.15), (100, 0.25)], 2.0, 2)[0] is False   # a resumed run's duplicate step: the later record wins
assert ac([(0, 0.1), (50, 0.3), (100, 0.3)], 0.0, 2)[0] is False                 # abort off
assert ac([(50, 0.3), (100, 0.3)], 2.0, 2)[0] is False                           # no step-0 reference: never fire
f, r = ac([(0, 0.2), (50, 0.4), (100, 0.41)], 2.0, 2); assert f and math.isclose(r[-1][1], 2.05)
print("qad351.abort_check: ok")
for k, (mlo, mmid, mhi) in ((1, (1.25e-5, 2.5e-5, 5e-5)), (4, (2.5e-5, 5e-5, 1e-4))):
    got = [2.5e-5 * math.sqrt(k) * m for m in (0.5, 1, 2)]
    assert all(math.isclose(x, y) for x, y in zip(got, (mlo, mmid, mhi))), (k, got)
print("lr axis (sqrt-scaled centre 2.5e-5 at K 1 x {0.5, 1, 2}): ok")
