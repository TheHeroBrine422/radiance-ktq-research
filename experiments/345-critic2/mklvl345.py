#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mklvl345.py SIZE [SIZE ..] (w345 X6, box2 CPU) -- the KTQ-V1.1 trunk level at SIZE = the shipped trunk (w214/lv/SIZE/trunk) with FIN<size>'s ckpt-1e+07 scales folded in
by rxq.swj.apply_level, exactly as w340's e4lvl340.py built v11-2.50 (FIN25). Out /data/q27/w345/lv/v11-SIZE/trunk (+ .done). Restartable."""
import os, sys
Q = "/data/q27"
sys.path.insert(0, f"{Q}/w345/code/tools/pipeline")
from rxq import swj  # noqa: E402
for size in sys.argv[1:]:
    fin = f"{Q}/queue/runs/FIN{size.replace('.', '')[:2]}/ckpt-1e+07"; out = f"{Q}/w345/lv/v11-{size}/trunk"
    if os.path.exists(f"{out}/.done"): print(size, "done already"); continue
    assert os.path.isdir(fin), fin
    n = swj.apply_level(f"{Q}/w214/lv/{size}/trunk", fin, out)
    open(f"{out}/.done", "w").write(f"{fin}\n"); print(size, "built from", fin, "scale vectors changed", n, flush=True)
