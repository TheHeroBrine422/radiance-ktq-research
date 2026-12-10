#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad339.py (w339) = qad326.py (--free-offload host) + qad335.py's --lc-docs / --lc-copies (w335's long-chat coverage rows). Both modules only patch qad220 (qad326: student /
Trainer / parser; qad335: the data plan + parser) on top of the one qad323 module, so importing both composes them. Without --lc-docs this is qad326 unchanged."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/data/q27/w326/code/experiments/326-grid-ftr"); sys.path.insert(0, "/data/q27/w326/code/experiments/323-break-queue")
import qad326                     # noqa: E402,F401  (imports qad323 from w326's deployed code)
sys.path.insert(0, "/data/q27/w335/code")
import qad335                     # noqa: E402,F401  (imports the same qad323 module: sys.modules)
assert qad335.X is qad326.qad323, "qad335 and qad326 must patch the same qad323 module"
if __name__ == "__main__":
    qad326.Q.main()
