#!/usr/bin/env python3
"""cbgen.py (w277): codebook value tables for bt.cpp. File = float32 [V][2^L], mean 0 / sd 1 over all entries (V-major), except lc1 (absolute units, fitted).
Codes (state s has L bits; same hash for every L):
  mad   q = bytesum(((s A + B) mod 2^32) & 0x3F3F3F3F) - 126, A 0xD0474B, B 0x2545F491           (production; exl3i_decode.c exl3i_mad_sum)
  i8c   mul1 bytesum of (s 0x83DCD12D mod 2^32), cubic warp x + 0.02 x^3 (renormalised, sd 1.0546900), int8 round clip +-127   (rxq/deq.py i8c)
  v2x   pair code, V = 2: h = s A + B (mod 2^32), h ^= h >> 15, g = h & 0x3F3F3F3F, w0 = g0 + g2 - 63, w1 = g1 + g3 - 63   (w267 vt.c)
  lc1   idx = ((A_L s) mod 2^L) >> (L - 6), 64-entry table T[idx]; A_16 = 0xA981 (cbkeff_tiles A1), A_L = odd round(2^L / phi) otherwise
"""
import numpy as np, sys, os, math

MAD_A, MAD_B = 0xD0474B, 0x2545F491
V2X_A = {  # w267 res.jsonl (searched multipliers); L24 reuses L20's
    (16, 2): 0x194CE1A1, (16, 4): 0x1912A48B, (16, 5): 0x164D9D13,
    (20, 2): 0x9500953D, (20, 4): 0xA42DE2CB, (20, 5): 0x853420ED,
    (24, 2): 0x9500953D, (24, 4): 0xA42DE2CB, (24, 5): 0x853420ED}


def states(L):
    return np.arange(1 << L, dtype=np.uint64)


def bytesum32(h):
    h = h.astype(np.uint64)
    return sum(((h >> np.uint64(8 * i)) & np.uint64(0xFF)) for i in range(4)).astype(np.int64)


def mad_q(L):
    h = ((states(L) * np.uint64(MAD_A) + np.uint64(MAD_B)) & np.uint64(0xFFFFFFFF)) & np.uint64(0x3F3F3F3F)
    return (bytesum32(h) - 126).astype(np.float64)


def i8c_q(L):
    """i8c, bit-for-bit the production decode (rxq/deq.py codebook_lut "i8c": fp16 mul1 value, float32 chain, fma emulated in float64) at any L"""
    h = (states(L) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bs = bytesum32(h).astype(np.float64)
    k_inv, k_bias = float(np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]), float(np.array([0xC931], dtype=np.uint16).view(np.float16)[0])
    v = ((1024.0 + bs) * k_inv + k_bias).astype(np.float16)
    s4 = np.float32(4.0) * np.float32(np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]); inv = np.float32(1.0) / s4
    C, SD, sd = np.float32(0.02), np.float32(1.0546900), np.float32(36.950135)
    x = (v.astype(np.float32) * inv) * (np.float32(1.0) / sd)
    a = (C * x) * x
    y = (a.astype(np.float64) * x.astype(np.float64) + x.astype(np.float64)).astype(np.float32) * (sd / SD)
    return np.clip(np.rint(y), np.float32(-127), np.float32(127)).astype(np.float64)


def v2x_q(L, kS):
    A = V2X_A[(L, kS)]
    h = ((states(L) * np.uint64(A) + np.uint64(MAD_B)) & np.uint64(0xFFFFFFFF))
    h = h ^ (h >> np.uint64(15))
    g = h & np.uint64(0x3F3F3F3F)
    b = [((g >> np.uint64(8 * i)) & np.uint64(0xFF)).astype(np.int64) for i in range(4)]
    return np.stack([(b[0] + b[2] - 63), (b[1] + b[3] - 63)]).astype(np.float64)


def lc1_A(L):
    if L == 16: return 0xA981
    a = int(round((1 << L) * (math.sqrt(5) - 1) / 2))
    return a | 1


def lc1_cells(L):
    return (((states(L) * np.uint64(lc1_A(L))) & np.uint64((1 << L) - 1)) >> np.uint64(L - 6)).astype(np.uint8)


def int8_table(q):
    """integer-grid values -> (int8 array, qs): value = q * qs, qs = 1 / sd(q) over all entries (unit variance; the mean is NOT removed: mad's q is the production integer, mean ~ 0)"""
    q = np.asarray(q, dtype=np.float64)
    assert np.all(q == np.rint(q)) and np.abs(q).max() <= 127
    return q.astype(np.int8), float(1.0 / q.std())


def write_cb(path, q8, qs):
    tmp = path + ".part"; np.ascontiguousarray(q8, dtype=np.int8).tofile(tmp); os.replace(tmp, path)
    open(path + ".qs", "w").write(repr(qs))


def read_qs(path):
    return float(open(path + ".qs").read())


def make(code, L, kS=None, out=None):
    if code == "mad": q8, qs = int8_table(mad_q(L))
    elif code == "i8c": q8, qs = int8_table(i8c_q(L))
    elif code == "v2x": q8, qs = int8_table(v2x_q(L, kS))
    else: raise SystemExit(code)
    if out: write_cb(out, q8, qs)
    return q8, qs


if __name__ == "__main__":
    code, L, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    make(code, L, int(sys.argv[4]) if len(sys.argv) > 4 else None, out)


def make_gf2(npz, out):
    """GF2 table (gf2_table.py output) -> int16 file, value = q * qs, values normalised to unit sd (their table has sd 0.9998), qs = max|v| / 32000"""
    v = np.load(npz)["v"].astype(np.float64); v = v / v.std(); qs = float(np.abs(v).max() / 32000.0)
    q = np.rint(v / qs).astype(np.int16)
    tmp = out + ".part"; q.tofile(tmp); os.replace(tmp, out); open(out + ".qs", "w").write(repr(qs))
