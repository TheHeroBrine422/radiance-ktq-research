#!/usr/bin/env python3
"""cmppy346.py BASE_eval.json ARM_eval.json [LABEL] (w346; VM) -- paired comparison of two trainer-path reads (eval-<set>.json: docs [{i, tokens, rows, kl_sum}]) with robust_paired + the 12-10 tail rule."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import perdoc346 as P
a = json.load(open(sys.argv[1]))["docs"]; b = json.load(open(sys.argv[2]))["docs"]
print(json.dumps({k: v for k, v in P.cmp(a, b, sys.argv[3] if len(sys.argv) > 3 else "").items() if k != "worst_ratio_docs"}))
