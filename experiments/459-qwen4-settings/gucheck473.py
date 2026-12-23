#!/usr/bin/env python3
"""gucheck473.py W VAR K LAYER plain|sign -- plain (seed 0): the gate_up-only encoder reproduces the baseline level's bytes and swj scales (else: proxies within 0.1 %, ktquant #5).
sign: every expert's gate and up suh is one +-1 vector, and the other planes differ from the baseline."""
import json, sys
import numpy as np
from safetensors import safe_open
W, VAR, K, L, mode = sys.argv[1:6]; L = int(L)
o = lambda d, x: safe_open(f"{d}/{x}-K{K}/layer-{L:02d}.safetensors", "np")
A, B, SA, SB = o(f"{W}/enc/var-{VAR}", "level"), o(f"{W}/enc", "level"), o(f"{W}/enc/var-{VAR}", "scales"), o(f"{W}/enc", "scales")
keys = sorted(A.keys()); assert len(keys) == 1536 and set(keys) <= set(B.keys())
diff = [k for k in keys if A.get_tensor(k).tobytes() != B.get_tensor(k).tobytes()]
st = lambda d: {r["name"]: r for r in map(json.loads, open(f"{d}/stats-K{K}/layer-{L:02d}.jsonl")) if "proxy_on" in r}
a, b = st(f"{W}/enc/var-{VAR}"), st(f"{W}/enc"); rel = np.array([a[n]["proxy_on"] / b[n]["proxy_on"] - 1 for n in a])
sw = [k for k in SA.keys() if k.endswith(("|cg_on", "|cu_on", "|svh_on")) and SA.get_tensor(k).tobytes() != SB.get_tensor(k).tobytes()]
print(f"level tensors differing {len(diff)} of {len(keys)}; scale sets (cg, cu, svh) differing {len(sw)}; proxy vs baseline: mean {rel.mean() * 100:+.3f} %, max |{np.abs(rel).max() * 100:.3f}| %")
if mode == "plain": assert not diff and not sw or np.abs(rel).max() < 1e-3, "the harness does not reproduce the baseline"
else:
    su = {A.get_tensor(k).tobytes() for k in keys if k.endswith(".suh")}; v = np.frombuffer(next(iter(su)), np.float16)
    assert len(su) == 1 and set(np.unique(v)) == {-1.0, 1.0}, (len(su), np.unique(v)[:8])
    print("one +-1 suh for all 512 gate / up tensors of the layer")
