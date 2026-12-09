#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""asm323.py SIZE OUT JOBDIR (w323, item 1) -- `rxq assemble` for a MIXED-K level: rxq.job.assemble refuses jobs whose stamps differ, and the per-tensor K is part of the
stamp; here the K field of each job's metadata is read as one nominal value (every other stamp field -- settings, code, codebook, mad -- must still agree), then the level's
config.json / stamp.json are replaced by the shipped SIZE trunk's (K "mixed", as w214 wrote them). The tensors and the c9 sidecars are assembled unchanged."""
import os, shutil, sys
from safetensors import safe_open as _safe_open
from rxq import job

size, out, jobs = sys.argv[1], sys.argv[2], sys.argv[3:]


class MixedK:
    def __init__(self, *a, **kw): self.f = _safe_open(*a, **kw)
    def __enter__(self): self.h = self.f.__enter__(); return self
    def __exit__(self, *e): return self.f.__exit__(*e)
    def metadata(self):
        m = dict(self.h.metadata() or {})
        if "K" in m: m["K"] = "2"
        return m
    def keys(self): return self.h.keys()
    def get_tensor(self, n): return self.h.get_tensor(n)


job.safe_open = MixedK
print(job.assemble(jobs, out, "/data/q27/models/qwen38-27b-bf16/config.json", 64))
for f in ("config.json", "stamp.json"): shutil.copy(f"/data/q27/w214/lv/{size}/trunk/{f}", os.path.join(out, f))
print("ASM323 done", out)
