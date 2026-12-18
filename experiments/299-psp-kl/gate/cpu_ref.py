#!/usr/bin/env python3
"""cpu_ref.py OUT.npz K [n] [seed] -- w299 gate: random (or loaded) tiles + per-tile V, encoded by w294's CPU psp (btlib.encode_psp_ord 'tc', the production-order
per-survivor encoder). The same arrays go to the GPU kernel (gate_gpu.py); compare.py checks the codes. Env W289_LIB = libbt.so (build: g++ -O3 -march=native -fopenmp
-shared -fPIC -o libbt.so btlib.cpp, AVX-512 host)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import btlib, cbgen


def pat_for(K):
    ka = int(K); n = round((K - ka) * 16)
    mask = sum(1 << i for i in range(16) if ((i + 1) * n) // 16 - (i * n) // 16)
    return ",".join(str(ka + ((mask >> i) & 1)) for i in range(16)) if n else str(ka)


def uchol(M):
    P = np.arange(15, -1, -1); return np.linalg.cholesky(M[np.ix_(P, P)])[np.ix_(P, P)]


def make_V(rng, n, mode="rand"):
    V = np.zeros((n, 16, 16), np.float32)
    for i in range(n):
        if mode == "rand":
            v = np.triu(rng.standard_normal((16, 16)) * 0.35, 1) + np.diag(1.0 + 0.3 * rng.random(16))
        else:                                              # a block-LDL-like SPD metric, visiting order PI_TC
            A = rng.standard_normal((16, 16)) * 0.5 + np.eye(16); M = A @ A.T / 16 + 0.05 * np.eye(16)
            v = uchol(M[np.ix_(btlib.PI_TC, btlib.PI_TC)]); v = v / np.sqrt(np.mean(np.diag(v) ** 2))
        V[i] = v
    return V


def cpu_encode(x, V, K, threads=8):
    """x (n, 256) sd-1 units in trellis order, V (n, 16, 16): one call per distinct V (the CPU API takes one V per call)"""
    btlib.PAT[float(K)] = pat_for(K)
    q = np.empty_like(x)
    for i in range(len(x)):
        q[i] = btlib.encode_psp_ord(x[i:i + 1], "mad", 16, K, V[i], "tc", threads=1, aos=False)[0][0]
    return q


if __name__ == "__main__":
    out, K = sys.argv[1], float(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 64; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n, 256)) * 0.95).astype(np.float32)
    V = make_V(rng, n, "spd" if seed % 2 == 0 else "rand")
    q = cpu_encode(x, V, K)
    q8, qs = btlib.table("mad", 16)
    np.savez(out, x=x, V=V, K=K, q_cpu=q, qs=qs)
    print("cpu ref", out, K, n, "qs", qs)
