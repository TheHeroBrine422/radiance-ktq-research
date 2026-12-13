import sys, time, ctypes, numpy as np, importlib.util
sys.path.insert(0, ".")
import vchain
spec = importlib.util.spec_from_file_location("deq", "/data/work/w361/rx/deq.py") if len(sys.argv) > 1 else None
sys.path.insert(0, "/workspace/forks/radiance-ktq-research-w361/tools/pipeline")
from rxq import deq
cb = deq.codebook_lut("mad").astype(np.float32); cb /= cb.std()
rng = np.random.default_rng(0)
# 1) n=1 integer K vs viterbi3 (same costs, same ring procedure)
L3 = ctypes.CDLL(sys.argv[1]); L3.viterbi_tiles_tb_st.argtypes = [ctypes.c_void_p]*3+[ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
for K in (2, 3, 4):
    x = rng.standard_normal((24, 256)).astype(np.float32); out = np.empty_like(x); st3 = np.empty(x.shape, np.uint16)
    L3.viterbi_tiles_tb_st(x.ctypes.data, out.ctypes.data, st3.ctypes.data, 24, cb.ctypes.data, K, 1)
    t = time.time(); st = vchain.encode_chains(x, cb, K, 0, vchain.chain_lengths(24, 1)); dt = time.time() - t
    v = cb[st]; e1 = ((v - x) ** 2).sum(); e3 = ((out - x) ** 2).sum()
    print(f"K{K}: n=1 vs viterbi3: identical states {np.mean(st == st3):.4f}, err {e1:.4f} vs {e3:.4f}  ({dt / 24 * 1000:.2f} ms/tile)")
