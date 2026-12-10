#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad339.py (w339) = qad326.py (--free-offload host) + qad335.py's --lc-docs / --lc-copies (w335's long-chat coverage rows). Both modules only patch qad220 (qad326: student /
Trainer / parser; qad335: the data plan + parser) on top of the one qad323 module, so importing both composes them. Without --lc-docs this is qad326's math unchanged.
Added logging: every optimizer step, the per-tensor norm of the freed tensors' summed step gradient (the host accumulators after clip-doc, before clip-gnorm) as a
`pergrad {json}` line in run.log (the user's gradient-outlier question; the same fp64 chunked sum qad326 uses for the total)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/data/q27/w326/code/experiments/326-grid-ftr"); sys.path.insert(0, "/data/q27/w326/code/experiments/323-break-queue")
import qad326                     # noqa: E402,F401  (imports qad323 from w326's deployed code)
sys.path.insert(0, "/data/q27/w335/code")
import qad335                     # noqa: E402,F401  (imports the same qad323 module: sys.modules)
assert qad335.X is qad326.qad323, "qad335 and qad326 must patch the same qad323 module"


def sqnorm_per(self):
    t0 = qad326.time.time(); self.wait(); t1 = qad326.time.time(); self.t["step_wait"] += t1 - t0
    self.per = [sum(float((c.double() ** 2).sum()) for c in a.split(512)) for a in self.acc]; self.t["norm"] += qad326.time.time() - t1
    return sum(self.per)


qad326.HostFree.sqnorm = sqnorm_per
_orig_run_group = qad326.Trainer.run_group


def run_group(self, ss, lr):
    out = _orig_run_group(self, ss, lr)
    if self.host is not None and getattr(self.host, "per", None) is not None:
        self.log("pergrad " + json.dumps({k.split("layers.")[1]: round(v ** 0.5, 6) for k, v in zip(self.keys, self.host.per)}))
    return out


qad326.Trainer.run_group = run_group
if __name__ == "__main__":
    qad326.Q.main()
