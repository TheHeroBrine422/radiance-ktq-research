#!/usr/bin/env python3
"""run361.py -- `python -m rxq quant ...` (CPU, RXQ_CPU_STANDIN=1) with chaincpu's Viterbi encoder (CHAIN_N env) instead of the greedy stand-in.
Same arguments as rxq quant (--device cpu). Adds: --no-cd (tile CD off: it cannot run on chains)."""
import os, sys
os.environ["RXQ_CPU_STANDIN"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.environ.get("RXQ_PIPE", os.path.join(HERE, "..", "..", "tools", "pipeline")))
from rxq import cpukern, engine
import chaincpu
chaincpu.install(cpukern)
_setup = engine.setup


def setup(*a, **k):
    Q = _setup(*a, **k); chaincpu.wrap_quantize_exl3(Q); return Q
engine.setup = setup
from rxq import job
job.engine.setup = setup
from rxq.__main__ import main
if __name__ == "__main__": main(sys.argv[1:])
