#!/usr/bin/env python3
"""run365.py (w365, #356) -- `python -m rxq quant ...` on the CPU (RXQ_CPU_STANDIN=1) with w361's exact Viterbi encoder (chain n = 1: plain tail-biting)
and a swappable V = 1 table code in place of mad.

env TAB_IN   npz (q8, step) of the table code to encode with; unset = mad (control arm).
env TAB_OUT  npz written after the tensor: the weighted-Lloyd refit of TAB_IN to this tensor's final-LDLQ encoder targets
             (entry = sum_w w x / sum_w w over the positions mapped to it; w = diag of the tile row's LDL block D = L_ii L_ii^T, the weight LDLQ puts on the
             residual of that input row; entries with no position keep their value; refit values go to int8 on the input table's own grid, step kept), plus the raw sums.
Only the quantizer's own LDLQ calls count (not the g-scale search samples).
"""
import os, sys, json
os.environ["RXQ_CPU_STANDIN"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for p in (os.environ.get("W361_SRC"), os.path.join(HERE, "..", "361-chained-tb")):
    if p: sys.path.insert(0, p)
sys.path.insert(0, os.environ.get("RXQ_PIPE", os.path.join(HERE, "..", "..", "tools", "pipeline")))
import numpy as np
import torch
from rxq import cpukern, engine, deq
import chaincpu, tab365

TAB_IN, TAB_OUT = os.environ.get("TAB_IN"), os.environ.get("TAB_OUT")
TAB_FLOAT = os.environ.get("TAB_FLOAT") == "1"      # float-table bound arm: encode with the npz's valf (refit means, no int8), refit again without rounding
ST = {"q8": None, "step": None, "val": None, "Dk": None, "acc": None, "ldlq_positions": 0}

if TAB_IN:
    z = np.load(TAB_IN)
    ST["q8"], ST["step"] = z["q8"].astype(np.int8), float(z["step"])
    ST["val"] = z["valf"] if TAB_FLOAT else tab365.values(ST["q8"], ST["step"])
    _tab_lut = tab365.lut_of_values(ST["val"])
    _orig_cl = deq.codebook_lut
    deq.codebook_lut = lambda cb, mad=None: _tab_lut.copy() if cb == "mad" else _orig_cl(cb, mad)       # every reader (encoder, C9, decode) sees the table
    deq._LUT.clear()

chaincpu.install(cpukern)            # CHAIN_N must be 1 (default): the plain tail-biting search
assert chaincpu.CFG["n"] == 1
_enc = cpukern.encode


def encode(tiles, ka, mask, cb):
    vals, st = _enc(tiles, ka, mask, cb)
    if TAB_OUT and ST["Dk"] is not None:
        fr = chaincpu._frame_ldlq()
        if fr is not None:
            lc = fr.f_locals
            a, c = lc["a"], lc["c"]
            a = (a.expand(c.shape) if a.shape != c.shape else a).reshape(-1).cpu().numpy().astype(np.int64)
            perm = lc["perm"].cpu().numpy()
            N = tiles.shape[0]; assert a.shape[0] == N
            wk = ST["Dk"][(a[:, None] * 16 + np.arange(16)[None, :])]               # [N, 16] weight of tile row r (input row a * 16 + r)
            wflat = np.repeat(wk, 16, axis=1)                                        # [N, 256], index r * 16 + c
            w = wflat[:, perm]                                                       # ring order, like the tiles
            x = tiles.detach().cpu().numpy().astype(np.float64)
            e = tab365.IDX[(st.numpy() & 0xFFFF)]
            acc = ST["acc"]
            ef = e.reshape(-1)
            acc["cnt"] += np.bincount(ef, minlength=tab365.NE)
            acc["wsum"] += np.bincount(ef, weights=w.reshape(-1), minlength=tab365.NE)
            acc["xw"] += np.bincount(ef, weights=(w * x).reshape(-1), minlength=tab365.NE)
            acc["xsum"] += np.bincount(ef, weights=x.reshape(-1), minlength=tab365.NE)
            acc["x2w"] += float((w * x * x).sum())
            ST["ldlq_positions"] += N * 256
    return vals, st


cpukern.encode = encode


def wrap_quantize(Q):
    """capture the LDL block diagonals (D_i = L_ii L_ii^T) from scaled_ldl's Cholesky; write the refit table after the tensor"""
    if getattr(Q.quantize_exl3, "_w365", False): return
    orig_sl, orig_qe = Q.scaled_ldl, Q.quantize_exl3

    def scaled_ldl(*a, **k):
        orig = torch.linalg.cholesky

        def chol(H, *aa, **kk):
            L = orig(H, *aa, **kk)
            m = L.shape[0] // 16
            blk = torch.diagonal(L.reshape(m, 16, m, 16), dim1=0, dim2=2).permute(2, 0, 1)       # [m, 16, 16] lower-triangular L_ii
            ST["Dk"] = (blk.double() ** 2).sum(-1).reshape(-1).cpu().numpy()                     # diag(L_ii L_ii^T)[r]
            return L
        torch.linalg.cholesky = chol
        try: return orig_sl(*a, **k)
        finally: torch.linalg.cholesky = orig

    def quantize_exl3(*a, **k):
        ST["Dk"] = None; ST["ldlq_positions"] = 0
        ST["acc"] = {"cnt": np.zeros(tab365.NE, np.int64), "wsum": np.zeros(tab365.NE), "xw": np.zeros(tab365.NE), "xsum": np.zeros(tab365.NE), "x2w": 0.0}
        r = orig_qe(*a, **k)
        if TAB_OUT:
            acc = ST["acc"]; Dk = ST["Dk"]
            assert acc["cnt"].sum() == ST["ldlq_positions"] == a[0].shape[0] * a[0].shape[1], (acc["cnt"].sum(), ST["ldlq_positions"], a[0].shape)
            v_old = np.asarray(ST["val"], dtype=np.float64)
            v_new, unused = tab365.refit(v_old, acc["wsum"], acc["xw"], acc["cnt"])
            q8, step = tab365.quantize_fixed_step(v_new, ST["step"])           # the table's own int8 grid (step kept)
            v_q = v_new if TAB_FLOAT else tab365.values(q8, step)
            info = {"unused_entries": unused, "positions": int(acc["cnt"].sum()), "D_min": float(Dk.min()), "D_max": float(Dk.max()), "D_mean": float(Dk.mean()),
                    "sd_old": float(v_old[tab365.IDX].std()), "sd_new": float(v_q[tab365.IDX].std()),
                    "float_refit_change": tab365.entry_change(v_old, v_new, acc["cnt"]), "int8_change": tab365.entry_change(v_old, v_q, acc["cnt"])}
            tmp = TAB_OUT + ".part.npz"
            np.savez(tmp, q8=q8, step=step, valf=v_new, q8_in=ST["q8"], step_in=ST["step"], cnt=acc["cnt"], wsum=acc["wsum"], xw=acc["xw"], xsum=acc["xsum"], x2w=acc["x2w"],
                     info=json.dumps(info))
            os.replace(tmp, TAB_OUT)
            print("TAB365", json.dumps(info), flush=True)
        return r
    quantize_exl3._w365 = True
    Q.scaled_ldl, Q.quantize_exl3 = scaled_ldl, quantize_exl3


_setup = engine.setup


def setup(*a, **k):
    Q = _setup(*a, **k)
    if TAB_OUT: wrap_quantize(Q)
    return Q


engine.setup = setup
from rxq import job
job.engine.setup = setup
from rxq.__main__ import main
if __name__ == "__main__": main(sys.argv[1:])
