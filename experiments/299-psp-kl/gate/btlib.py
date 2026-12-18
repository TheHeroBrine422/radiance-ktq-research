"""btlib.py (w289): ctypes wrapper of libbt.so (bt.cpp exact tail-biting encoder, w277) + mad tables; vit(L) = a drop-in for trellis.vit(x, cb, K)."""
import ctypes, os
import numpy as np
import cbgen

PAT = {1: "1", 2: "2", 2.5: "2,3", 3: "3", 4: "4"}
_lib = None
_tabs = {}


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.environ.get("W289_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libbt.so"))
        _lib.bt_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        _lib.bt_encode.restype = ctypes.c_int
        _lib.bt_encode_psp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int]
        _lib.bt_encode_psp.restype = ctypes.c_int
        _lib.bt_encode_psp_nbest.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int]
        _lib.bt_encode_psp_nbest.restype = ctypes.c_int
        _lib.bt_encode_psp_ord.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _lib.bt_encode_psp_ord.restype = ctypes.c_int
        _lib.bt_encode_psp_aos.argtypes = _lib.bt_encode_psp_ord.argtypes
        _lib.bt_encode_psp_aos.restype = ctypes.c_int
        _lib.bt_encode_psp_full.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_char_p,
                                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        _lib.bt_encode_psp_full.restype = ctypes.c_int
    return _lib


def table(code, L):
    if (code, L) not in _tabs:
        q8, qs = cbgen.make(code, L)
        _tabs[code, L] = (np.ascontiguousarray(q8), qs)
    return _tabs[code, L]


def encode(x, code, L, K, threads=None):
    """x [n, 256] (sd-1 units) -> (q [n, 256] float32, per-tile SSE float64, tail-biting failures)"""
    q8, qs = table(code, L)
    x = np.ascontiguousarray(x, dtype=np.float32); out = np.empty_like(x); cost = np.empty(len(x), dtype=np.float64)
    thr = threads or int(os.environ.get("W289_THREADS", "1"))
    bad = lib().bt_encode(x.ctypes.data, out.ctypes.data, cost.ctypes.data, len(x), q8.ctypes.data, ctypes.c_float(qs), L, PAT[float(K)].encode(), thr)
    return out, cost, bad


def vit_for(code, L, acc=None):
    def vit(x, cb, K):
        q, c, bad = encode(x, code, L, K)
        if acc is not None: acc["bad"] = acc.get("bad", 0) + bad; acc["sse"] = acc.get("sse", 0.0) + float(c.sum()); acc["n"] = acc.get("n", 0) + x.size
        return q
    return vit


def encode_psp(x, code, L, K, V, threads=None):
    """per-survivor block-LDLQ encode (CV-C1). x [n, 256] sd-1 units, rows of the tiles = 16 rows x 16 columns row-major; V [16, 16] upper triangular = inv(U_bb) in the same units as x.
    -> (q, per-tile survivor loss |(x - q) V|^2 in x units (sd-1), tail-biting failures)"""
    q8, qs = table(code, L)
    x = np.ascontiguousarray(x, dtype=np.float32); out = np.empty_like(x); cost = np.empty(len(x), dtype=np.float64)
    V = np.ascontiguousarray(V, dtype=np.float32); assert V.shape == (16, 16)
    thr = threads or int(os.environ.get("W289_THREADS", "1"))
    bad = lib().bt_encode_psp(x.ctypes.data, out.ctypes.data, cost.ctypes.data, len(x), q8.ctypes.data, ctypes.c_float(qs), L, PAT[float(K)].encode(), V.ctypes.data, thr)
    return out, cost, bad


def encode_psp_nbest(x, code, L, K, V, ncand, threads=None):
    """w294: ncand per-survivor block-LDLQ candidates per tile (distinct tail-biting start memories from pass 1's ncand cheapest end memories).
    -> (q [n, ncand, 256], cost [n, ncand] survivor loss in x units (1e30 x qs^2 = unusable), tail-biting failures of candidate 0); candidate 0 == encode_psp"""
    q8, qs = table(code, L)
    x = np.ascontiguousarray(x, dtype=np.float32); n = len(x); out = np.empty((n, ncand, 256), dtype=np.float32); cost = np.empty((n, ncand), dtype=np.float64)
    V = np.ascontiguousarray(V, dtype=np.float32); assert V.shape == (16, 16)
    thr = threads or int(os.environ.get("W289_THREADS", "1"))
    bad = lib().bt_encode_psp_nbest(x.ctypes.data, out.ctypes.data, cost.ctypes.data, n, ncand, q8.ctypes.data, ctypes.c_float(qs), L, PAT[float(K)].encode(), V.ctypes.data, thr)
    return out, cost, bad


# ---- w294: trellis visiting orders of a tile. A proxy tile is 16 output rows x 16 input columns, row-major (index 16 r + j). ----
PI_TC = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]     # production: the input-row visiting order of one output channel


def order(name):
    """-> (seq [256]: proxy-tile index coded at trellis step t, col_of, pos_of, reset_after, ncol, pi [16]: input column at slot position p).
    'rowmajor' = the proxy's order (w289): output row r's 16 inputs at steps 16 r .. 16 r + 15, in natural input order.
    'tc' = exllamav3's tensor_core_perm on its (16 input x 16 output) tile: steps 32 g .. 32 g + 31 code output channels g and g + 8,
    4 input rows of one, 4 of the other, ...; each channel's inputs in the order PI_TC."""
    seq = np.zeros(256, np.int64); col = np.zeros(256, np.uint8); pos = np.zeros(256, np.uint8); rst = np.zeros(256, np.uint8)
    if name == "rowmajor":
        for t in range(256): seq[t] = t; pos[t] = t % 16; rst[t] = t % 16 == 15
        return seq, col, pos, rst, 1, list(range(16))
    assert name == "tc"
    for t in range(256):
        u, w = t // 8, t % 8; c0, r0 = u // 4, (u % 4) * 2
        oc = c0 + 8 * (w // 4); ir = [r0, r0 + 1, r0 + 8, r0 + 9][w % 4]
        seq[t] = oc * 16 + ir; col[t] = w // 4; pos[t] = (u % 4) * 4 + w % 4; rst[t] = t % 32 == 31
        assert PI_TC[pos[t]] == ir
    return seq, col, pos, rst, 2, PI_TC


def encode_psp_ord(xs, code, L, K, Vpi, ordname, threads=None, aos=None):
    """per-survivor block-LDLQ encode of tiles given IN TRELLIS ORDER (xs [n, 256] = tile[:, seq]); Vpi upper triangular in the slot visiting order.
    -> (q in trellis order, survivor loss, tail-biting failures)"""
    q8, qs = table(code, L); seq, col, pos, rst, ncol, _ = order(ordname)
    xs = np.ascontiguousarray(xs, dtype=np.float32); out = np.empty_like(xs); cost = np.empty(len(xs), dtype=np.float64)
    Vpi = np.ascontiguousarray(Vpi, dtype=np.float32); col = np.ascontiguousarray(col); pos = np.ascontiguousarray(pos); rst = np.ascontiguousarray(rst)
    thr = threads or int(os.environ.get("W289_THREADS", "1"))
    if aos is None: aos = os.environ.get("W294_AOS", "1") == "1"
    f = lib().bt_encode_psp_aos if aos else lib().bt_encode_psp_ord      # aos: survivor-major pend layout, bit-identical, faster
    bad = f(xs.ctypes.data, out.ctypes.data, cost.ctypes.data, len(xs), q8.ctypes.data, ctypes.c_float(qs), L, PAT[float(K)].encode(), Vpi.ctypes.data,
                                  col.ctypes.data, pos.ctypes.data, rst.ctypes.data, ncol, thr)
    return out, cost, bad


def encode_psp_full(xs, code, L, K, V, Vrot, threads=None):
    """w294: per-survivor search under a full per-tile metric. xs [n, 256] in trellis order; V, Vrot [n, 256, 256] upper triangular in the visiting order
    (Vrot: of the order rotated by 128 steps), V V^T = the tile metric. -> (q in trellis order, survivor loss, tail-biting failures)"""
    q8, qs = table(code, L)
    xs = np.ascontiguousarray(xs, dtype=np.float32); out = np.empty_like(xs); cost = np.empty(len(xs), dtype=np.float64)
    V = np.ascontiguousarray(V, dtype=np.float32); Vrot = np.ascontiguousarray(Vrot, dtype=np.float32); assert V.shape == (len(xs), 256, 256) == Vrot.shape
    thr = threads or int(os.environ.get("W289_THREADS", "1"))
    bad = lib().bt_encode_psp_full(xs.ctypes.data, out.ctypes.data, cost.ctypes.data, len(xs), q8.ctypes.data, ctypes.c_float(qs), L, PAT[float(K)].encode(), V.ctypes.data, Vrot.ctypes.data, thr)
    return out, cost, bad
