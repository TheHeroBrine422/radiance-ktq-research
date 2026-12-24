#!/usr/bin/env python3
"""labels481.py (VM): stored KL reads and per-tensor errors of the 2B levels, by level name of mkspecs481.py.  Opens kl-K / K2 / K3 (w436 / w446 / w448 / w453 / w460) and w464's L / TL by explicit name; never U, U2, V1, V2, AUD."""
import glob, json, os
import numpy as np
F = "/workspace/forks/radiance-ktq-research-w4"
W448, W464 = "/workspace/rad-local/workers/w448/res", "/var/tmp/ktqar-pe/reads"
D460, D453, D446, D436 = F + "60/data/kl-model-2b-w460/res", F + "53/data/kl-model-2b-w453/res", F + "46/data/kl-model-2b-design/res", F + "36/data/kl-model-2b/res"
LL459 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/layer-local-2b/res")
ROOTS = ("root", "root-s3", "root-s4", "root-s5", "w440-s1", "w440-s2", "w440-s3")
CAND = ("p0120", "p0122", "p0102", "p0013", "p0069", "p0025", "p0101", "p0021", "p0037", "p0072", "p0065", "p0001")


def rdir(n):
    """result directory (K slices) of a level name"""
    if n.startswith("fz-"): return f"{D460}/{n}"
    if n == "e0035-s1": return f"{D460}/{n}/swj-none"
    for d in (W448, D453, D446, D436, LL459):
        if os.path.exists(f"{d}/{n}/kl-K3.json"): return f"{d}/{n}"
    return None


def read(n, sl="K"):
    """(kl per document, rows per document) or None; sl = K (K + K2 + K3) | L | TL"""
    k, r = [], []
    if sl == "K":
        d = rdir(n)
        if d is None or not os.path.exists(f"{d}/kl-K3.json"): return None
        fs = [f"{d}/kl-{s}.json" for s in ("K", "K2", "K3")]
    else:
        fs = sorted(glob.glob(f"{W464}/{sl}/{n.replace('x464-', '')}@*.json"))[:1]
        if not fs: return None
    for f in fs: j = json.load(open(f)); k += j["kl_sum"]; r += j["rows"]
    return np.array(k), np.array(r, float)


def errs(n):
    """(sum E_in, sum E_out) on held-out rows, or None"""
    d = rdir(n)
    if d is None or not os.path.exists(f"{d}/metrics.json"): return None
    t = [v for v in json.load(open(f"{d}/metrics.json"))["tensors"].values() if "e_out_real" in v]
    return sum(v["e_in_real"] for v in t), sum(v["e_out_real"] for v in t)


def boot(k, k0, n=2000, seed=481):
    """pooled change in % and its document-bootstrap standard error (paired)"""
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(k), (n, len(k)))
    return 100 * (k.sum() / k0.sum() - 1), float(np.std(100 * (k[ix].sum(1) / k0[ix].sum(1) - 1)))


if __name__ == "__main__":
    for n in ("root-none", "root-swj", "root", "p0120-s1", "dial-gu-300", "e0035-s1", "x464-r0013", "attn-g05-b2", "rand-p0106", "smoke-noop", "e0001-fz"):
        r = read(n, "L" if n.startswith("x4") else "K"); e = errs(n); print(n, None if r is None else (len(r[0]), r[0].sum() / r[1].sum()), e)
