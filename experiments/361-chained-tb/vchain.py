"""vchain.py (w361): ctypes wrapper of vchain.c -- the chained tail-biting Viterbi search (n tiles = one ring of 256 n steps)."""
import ctypes, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        so = os.environ.get("VCHAIN_SO", os.path.join(HERE, "libvchain.so"))
        if not os.path.exists(so):
            subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", os.path.join(HERE, "vchain.c"), "-o", so])
        _LIB = ctypes.CDLL(so)
        _LIB.vc_encode.restype = ctypes.c_int
        _LIB.vc_encode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int]
    return _LIB


def d16(ka, mask):
    return np.array([ka + ((mask >> i) & 1) for i in range(16)], dtype=np.int32)


def encode_chains(x, cb, ka, mask, clen, ntry=1):
    """x [ntiles, 256] f32 (ring order), cb [65536] f32, chains = consecutive runs of clen[k] tiles (sum = ntiles)
    -> states [ntiles, 256] uint16"""
    x = np.ascontiguousarray(x, dtype=np.float32); cb = np.ascontiguousarray(cb, dtype=np.float32)
    clen = np.ascontiguousarray(clen, dtype=np.int32); cstart = np.concatenate([[0], np.cumsum(clen)[:-1]]).astype(np.int32)
    assert int(clen.sum()) == x.shape[0] and x.shape[1] == 256
    st = np.empty(x.shape, dtype=np.uint16); dd = d16(ka, mask)
    assert dd.min() >= 1, "K < 1 (0-bit steps) not supported"
    rc = lib().vc_encode(x.ctypes.data, st.ctypes.data, cstart.ctypes.data, clen.ctypes.data, len(clen), cb.ctypes.data, dd.ctypes.data, ntry)
    assert rc == 0, "infeasible constrained run"
    return st


def chain_lengths(ntiles, n):
    """consecutive chains of n tiles, the last one shorter"""
    q, r = divmod(ntiles, n)
    return np.array([n] * q + ([r] if r else []), dtype=np.int32)
