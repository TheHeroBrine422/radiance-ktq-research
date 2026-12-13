#!/usr/bin/env python3
"""qad361_wrap.py QAD323.py ARGS.. -- runs qad323 (the read path of ev323) with rxq.deq's decode patched for chained levels: a tensor with
<level>/chain/<key>.safetensors ("prev") is decoded with decode_chain (windows that start before the tile's ring bit 0 read the previous tile of its chain);
every other tensor (and the head) decodes as usual. env CHAIN_DIR = the level's chain dir (absent / empty = no chained tensors); CODE361 = dir of decode_chain.py."""
import os, runpy, sys
sys.path.insert(0, os.environ["QAD_PIPELINE"]); sys.path.insert(0, os.environ["CODE361"])
from rxq import deq
import decode_chain
from safetensors import safe_open
CH = os.environ.get("CHAIN_DIR", "")


class Prevs:
    def _p(self, k): return os.path.join(CH, f"{k}.safetensors")
    def __contains__(self, k): return bool(CH) and os.path.exists(self._p(k))
    def __getitem__(self, k):
        with safe_open(self._p(k), "pt") as f: return f.get_tensor("prev")


decode_chain.install(deq, Prevs())
script = sys.argv[1]; sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
