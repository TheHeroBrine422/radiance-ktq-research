"""tab365.py (w365, #356): V = 1 table codes on mad's hash for the CPU quantizer.

The code: state s (16 bit) -> hash t = (s * 0xd0474b + 0x2545f491) mod 2^32 -> table index idx = t >> 20 (12 bits) -> value = table[idx]
(prog355.h: i=0;A=d0474b;B=2545f491;t=lut;b=12;sh=20, the #355 / w359 LUT terminal). A table = int8 q [4096] + a float step: value = q * step.
Values go to the quantizer as float32 LUT[65536] rounded through f16 (the decoder's precision, as mad's LUT).
"""
import numpy as np

A, B = 0xD0474B, 0x2545F491
LB, SH = 12, 20
NE = 1 << LB
GLOBAL_KS = (2.0, 2.5, 3.0, 4.0)


def idx_map():
    """index of every 16-bit state into the 4096-entry table"""
    s = np.arange(65536, dtype=np.uint64)
    t = (s * np.uint64(A) + np.uint64(B)) & np.uint64(0xFFFFFFFF)
    return ((t >> np.uint64(SH)) & np.uint64(NE - 1)).astype(np.int64)


IDX = idx_map()


def lut_of(q8, step):
    """float32 [65536] value of every state: (q * step) rounded through f16"""
    v = (np.asarray(q8, dtype=np.float64)[IDX] * float(step)).astype(np.float16)
    return v.astype(np.float32)


def lut_of_values(v):
    """float32 [65536] state values of an arbitrary float table (f16-rounded): the float-table bound arms"""
    return np.asarray(v, dtype=np.float64)[IDX].astype(np.float16).astype(np.float32)


def band(K):
    """nearest fitted global-table K (2 / 2.5 / 3 / 4), ties to the lower"""
    return min(GLOBAL_KS, key=lambda k: (abs(k - K), k))


def global_table(path):
    """/data/work/w359/lut1/lut.b12.K<k>.L16.lut: int8 [4096]; step = 1 / sd of the 65536 state values (the mean kept: cs355 table_qs convention)"""
    q8 = np.fromfile(path, dtype=np.int8)
    assert q8.shape == (NE,), q8.shape
    q = q8.astype(np.float64)[IDX]
    return q8, 1.0 / float(q.std())


def quantize_values(val):
    """Lloyd means (float) -> int8 table on the max-abs grid (q = round(v * 127 / max), step = max / 127)"""
    mx = float(np.abs(val).max())
    q8 = np.clip(np.rint(val * (127.0 / mx)), -127, 127).astype(np.int8)
    return q8, mx / 127.0


def quantize_fixed_step(val, step):
    """Lloyd means -> int8 on the table's own grid (q = round(v / step), +-127): per entry the nearest grid point to the centroid, so the table
    in-sample never does worse than the input table at the same assignments (the step is free in the format: it folds into the scale)"""
    return np.clip(np.rint(np.asarray(val) / float(step)), -127, 127).astype(np.int8), float(step)


def values(q8, step):
    return np.asarray(q8, dtype=np.float64) * float(step)


def state_sd(q8, step):
    return float((values(q8, step)[IDX]).std())


def entry_change(v_old, v_new, cnt=None):
    """RMS change of the entry values, in units of the old table's SD over states: (unweighted over entries, usage-weighted by cnt, relative RMS of v_new vs v_old)"""
    sd = float(v_old[IDX].std())
    d = (v_new - v_old) / sd
    out = {"rms_entries": float(np.sqrt((d ** 2).mean())), "max_abs": float(np.abs(d).max())}
    if cnt is not None and cnt.sum() > 0:
        out["rms_usage_weighted"] = float(np.sqrt((cnt * d ** 2).sum() / cnt.sum()))
    return out


def refit(val_old, wsum, xw, cnt):
    """weighted Lloyd means (xw / wsum); entries with no position keep their old value"""
    new = val_old.copy(); m = wsum > 0
    new[m] = xw[m] / wsum[m]
    return new, int((~m).sum())
