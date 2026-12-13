#!/usr/bin/env python3
"""test_tab.py CS355X LUTFILE OUTDIR: tab365's idx map + state values == cs355x dump of the same LUT program (code=v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=lut;b=12;sh=20;F=LUTFILE)"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tab365
cs, lut, out = sys.argv[1:4]
spec = f"v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=lut;b=12;sh=20;F={lut}"
subprocess.check_call([cs, "dump", f"code={spec}", "L=16", f"out={out}/dump.i16"])
q = np.fromfile(f"{out}/dump.i16", dtype=np.int16)
q8, step = tab365.global_table(lut)
ref = q8.astype(np.int16)[tab365.IDX]
assert q.shape == ref.shape and (q == ref).all(), "idx map differs from cs355x"
print("idx map == cs355x dump: OK", q.shape)
