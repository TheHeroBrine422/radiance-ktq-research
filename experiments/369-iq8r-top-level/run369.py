#!/usr/bin/env python3
"""run369.py (w369, #360) -- `python -m rxq quant ...` on the CPU (RXQ_CPU_STANDIN=1): the production quantizer path (calib H_in, H_out-blocks
two-sided LDLQ, #117 block order, scale refit; su / sv signs + Hadamard 128 both sides) with one of two encoders:

  I8_MODE unset   trellis: w361's exact AVX-512 Viterbi (chain n = 1 = plain tail-biting), mad codebook, K from -K (the control levels)
  I8_MODE=tensor  int8: plain rounding to one uniform grid q * D, q in [-127, 127] (LDLQ + rounding = GPTQ). The step is the quantizer's own
                  global scale search (g_scale: sample-tile MSE over the clip / granularity trade-off), so the record is the KTQ one
                  (suh / svh f16 + codes) with int8 codes instead of trellis words. Per-output-channel scale = svh (as every KTQ tensor).
  I8_MODE=col     int8 + one f32 step per output column of the rotated domain (IQ8R's per-row scale; applied before the output
                  Hadamard): D_j = c_j / 127, c_j the MSE-best clip of column j of the regularized weight (ratios 0.50..1.00 of its max)
  I8_MODE=g128    int8 + one step per (128-input-row block, output column) (G128), same clip search per group
  I8_MODE=tmse    int8, one global step = the MSE-best clip over the whole regularized weight (instead of g_scale's sample search)
  I8_MODE=ob128   int8 + one step per 128-column block of the rotated output: block-constant, so it commutes with the output Hadamard
                  and folds into svh (no new plane: the format of `tensor`)

I8_BITS (default 8): narrower signed integer codes on the same machinery, q in [-(2^(b-1) - 1), 2^(b-1) - 1] (b = 6, 7: the "where does an
integer grid beat the trellis" probe; stored here in int8 bytes, a real format would pack them -- IQR's iN forms). The g_scale grid D0 scales by 2^(8 - b).
Run with -K 8 for the int8 modes (ldlq_drift(8) = 1, 16 K = 128 int16 words a tile = the 256 int8 codes; the stored "trellis" is the int8
codes, two per int16). Steps are computed from the weight the LDLQ actually sees (frame local of ldlq_2hess_blocks / ldlq, after #117's
permutation), lazily per tensor. The g_scale search's sample calls (outside LDLQ) use the global grid in every mode (col / g128 are
scale-equivariant, so the search does not change their result). Tile CD and C9 must be off (--set quant.tile_cd.enable=false
--set post.c9.enable=false): both read trellis codes.
"""
import os, sys
os.environ["RXQ_CPU_STANDIN"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for p in (os.environ.get("W361_SRC"), os.path.join(HERE, "..", "361-chained-tb")):
    if p: sys.path.insert(0, p)
sys.path.insert(0, os.environ.get("RXQ_PIPE", os.path.join(HERE, "..", "..", "tools", "pipeline")))
import numpy as np
import torch
from rxq import cpukern, engine
import chaincpu

MODE = os.environ.get("I8_MODE") or None
assert MODE in (None, "tensor", "col", "g128", "tmse", "ob128"), MODE
GROUP = {"col": (0, 1), "g128": (128, 1), "tmse": (0, 0), "ob128": (0, 128)}   # (input rows, output columns) a step; 0 = all
BITS = int(os.environ.get("I8_BITS", "8")); assert 4 <= BITS <= 8, BITS
QMAX = (1 << (BITS - 1)) - 1
D0 = 0.04 * (1 << (8 - BITS))              # the global grid step in the regularized domain (rms ~1.24 * g): +-5.08 at g = 1; g_scale picks the clip
CLIP_RATIOS = np.linspace(0.5, 1.0, 26)
ST = {"wid": None, "step": None, "clip_frac": [0, 0]}

chaincpu.install(cpukern)
assert chaincpu.CFG["n"] == 1


def _frame():
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name in ("ldlq_2hess_blocks", "ldlq_2hess", "ldlq"): return f
        f = f.f_back
    return None


def best_steps(X):
    """X [m, groups] f64 (each column one scale group) -> per-group step c / QMAX with c the MSE-best clip among CLIP_RATIOS * max|x|"""
    mx = np.abs(X).max(0); mx[mx <= 0] = 1e-30
    best_e = np.full(X.shape[1], np.inf); best_d = mx / QMAX
    for r in CLIP_RATIOS:
        d = r * mx / QMAX
        e = ((np.clip(np.rint(X / d), -QMAX, QMAX) * d - X) ** 2).sum(0)
        b = e < best_e; best_e[b] = e[b]; best_d[b] = d[b]
    return best_d


def steps_for(lc):
    """per-element step map [k, n] of the tensor being encoded (MODE col / g128), cached by the LDLQ weight's identity"""
    W = lc["weight"]
    if ST["wid"] is not W:
        X = W.detach().cpu().double().numpy()
        k, n = X.shape
        rb, cb = GROUP[MODE]; rb = rb or k; cb = cb or n
        G = X.reshape(k // rb, rb, n // cb, cb).transpose(1, 3, 0, 2).reshape(rb * cb, -1)          # one column a group
        d = best_steps(G).reshape(k // rb, n // cb)
        S = np.repeat(np.repeat(d, rb, axis=0), cb, axis=1)
        ST["wid"], ST["step"] = W, np.ascontiguousarray(S, dtype=np.float32)
        ST["step_stats"] = (float(S.min()), float(np.median(S)), float(S.max()))
    return ST["step"]


def encode(tiles, ka, mask, cb):
    """uniform int8 grid; returns (values, codes q + 128 as the 'states')"""
    x = tiles.detach().to("cpu", torch.float32).numpy()
    D = D0
    fr = _frame()
    if MODE in GROUP and fr is not None:
        lc = fr.f_locals; S = steps_for(lc)
        a, c = lc["a"], lc["c"]
        a = (a.expand(c.shape) if a.shape != c.shape else a).reshape(-1).cpu().numpy().astype(np.int64)
        c = c.reshape(-1).cpu().numpy().astype(np.int64)
        perm = PERM()
        rr, cc = perm // 16, perm % 16                                        # ring position p = natural (row rr, col cc) of the tile
        D = S[(a[:, None] * 16 + rr[None, :]), (c[:, None] * 16 + cc[None, :])]
    q = np.rint(x / D)
    if fr is not None:                                                            # LDLQ calls only (not the g_scale search samples)
        ST["clip_frac"][0] += int((np.abs(q) > QMAX).sum()); ST["clip_frac"][1] += q.size
    q = np.clip(q, -QMAX, QMAX)
    return torch.from_numpy((q * D).astype(np.float32)), torch.from_numpy((q + 128).astype(np.int64))


_PERM = []


def PERM():
    if not _PERM:
        Q = sys.modules["exllamav3.modules.quant.exl3_lib.quantize"]
        _PERM.append(Q.tensor_core_perm(torch.device("cpu")).cpu().numpy().astype(np.int64))
    return _PERM[0]


def pack_int8(states, ka, mask):
    """codes q + 128 (..., 256) -> int8 q two per int16 (..., 128): the record's bytes"""
    q = (states.reshape(-1, 256).to("cpu", torch.int64).numpy() - 128).astype(np.int8)
    return torch.from_numpy(q.view(np.int16).reshape(*states.shape[:-1], 128).copy())


if MODE is not None:
    cpukern.encode = encode
    cpukern.pack = pack_int8

    _setup = engine.setup

    def setup(*a, **k):
        Q = _setup(*a, **k)
        if getattr(Q.quantize_exl3, "_w369", False): return Q
        orig = Q.quantize_exl3

        def qe(*aa, **kk):
            ST["wid"] = None; ST["clip_frac"] = [0, 0]; ST.pop("step_stats", None)
            assert float(aa[2]["K"]) == 8, "int8 modes run at -K 8"
            r = orig(*aa, **kk)
            print("I8369", MODE, "bits", BITS, "clipped", ST["clip_frac"][0], "of", ST["clip_frac"][1], "steps", ST.get("step_stats"), "g_scale", aa[2].get("g_scale"), flush=True)
            return r
        qe._w369 = True
        Q.quantize_exl3 = qe
        return Q
    engine.setup = setup
    from rxq import job
    job.engine.setup = setup

from rxq.__main__ import main
if __name__ == "__main__": main(sys.argv[1:])
