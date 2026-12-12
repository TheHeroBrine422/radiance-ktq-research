#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""plancheck351.py OUTDIR < CMD.json (w351, box2 CPU, no card) -- build a cell's data plan exactly as its trainer would (qad351's parser + qad349's
build_data on the trainer command printed by `run351.py train CELL --dry`, first line) into OUTDIR, and print optimizer steps, rows at the budget, warmup steps,
windows / step and the order checksum. Used to check that 2.84M rows fit the legacy mix at every K and to report the steps per batch size."""
import json, os, sys
from fractions import Fraction
cmd = json.loads(sys.stdin.readline()); out = sys.argv[1]
sys.path.insert(0, os.path.dirname(cmd[1]))
sys.argv = [cmd[1]] + cmd[2:]
import qad351  # noqa: E402
Q = qad351.Q
a = Q.parser().parse_args(cmd[2:]); a.out = out; os.makedirs(out, exist_ok=True)
if a.order_seed is not None: a.seed = a.order_seed


class D:
    rank, world = 0, 1
    def barrier(self): pass


lines = []
P = Q.build_data(a, D(), lambda s, all_ranks=False: lines.append(s))
for l in lines:
    if any(k in l for k in ("qad349 rotate", "plan:", "corpus", "fixed eval")): print(l)
steps, cum, last = P["steps"], P["cum"], P["last"]
NU = last; warm = max(1, round(float(Fraction(a.warmup_frac)) * NU)) if a.warmup_frac else a.warmup
print(json.dumps({"K": a.windows_per_step, "opt_steps": int(NU), "rows_at_end": int(cum[last - 1]), "data_rows": int(cum[-1]), "warmup_steps": warm,
                  "rows_per_step": round(float(cum[last - 1]) / NU, 1), "snap_at": a.snap_at}))
