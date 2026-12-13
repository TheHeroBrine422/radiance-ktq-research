"""chaincpu.py (w361): the production quantizer (rxq / the fork's quantize.py: H_in + H_out-blocks two-sided LDLQ, mad codebook, scale refit,
C9) on the CPU with rxq.cpukern's stand-in trellis encoder replaced by vchain's real Viterbi search, optionally CHAINED.

env CHAIN_N (default 1): tiles per ring. A batch of tiles a kernel call gets (ldlq_2hess_blocks: one anti-diagonal of every 128-column group
at once, flattened group-major) is cut into consecutive chains of CHAIN_N tiles, the last one shorter (partial chains at the matrix corners);
every chain is one tail-biting ring of 256 n steps. CHAIN_N = 1 is the plain per-tile tail-biting search (the control arm).
env CHAIN_NTRY (default 1): wrap-group candidates (exllamav3's NTRY 1).
Chain topology is recorded per tensor as <key>.chainprev (int32 [tiles_k, tiles_n]: flat index of the tile whose end bits the tile's first
windows read; a chain's first tile reads the chain's last) next to the usual trellis / suh / svh: rxq.deq has no decoder for it, decode_chain.py does.
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vchain

CFG = {"n": int(os.environ.get("CHAIN_N", "1")), "ntry": int(os.environ.get("CHAIN_NTRY", "1"))}
STATE = {"prev": None, "shape": None, "calls": 0, "tiles": 0}
_LUT = {}


def _frame_ldlq():
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name == "ldlq_2hess_blocks": return f
        f = f.f_back
    return None


def install(cpukern, Q=None):
    from rxq import deq

    def encode(tiles, ka, mask, cb):
        if cb not in _LUT: _LUT[cb] = deq.codebook_lut(cb).astype(np.float32)
        lut = _LUT[cb]
        x = tiles.detach().to("cpu", torch.float32).contiguous().numpy()
        N = x.shape[0]; n = CFG["n"]
        clen = vchain.chain_lengths(N, n)
        st = vchain.encode_chains(x, lut, int(ka), int(mask), clen, CFG["ntry"])
        STATE["calls"] += 1; STATE["tiles"] += N
        fr = _frame_ldlq()
        if fr is not None:                                  # the matrix's own LDLQ batches: record the chain topology
            lc = fr.f_locals; kt, nt = int(lc["tiles_k"]), int(lc["tiles_n"])
            if STATE["prev"] is None or STATE["shape"] != (kt, nt) or STATE["owner"] is not lc["encoded"]:
                STATE["prev"] = np.full((kt, nt), -1, dtype=np.int32); STATE["shape"] = (kt, nt); STATE["owner"] = lc["encoded"]
            a = lc["a"]; c = lc["c"]
            a = a.expand(c.shape) if a.shape != c.shape else a
            flat = (a.reshape(-1).cpu().numpy().astype(np.int64) * nt + c.reshape(-1).cpu().numpy().astype(np.int64))
            assert flat.shape[0] == N, (flat.shape, N)
            p = 0
            for L in clen:
                ids = flat[p:p + L]; prv = np.roll(ids, 1)          # tile r reads tile r-1; the chain's first reads its last
                STATE["prev"].reshape(-1)[ids] = prv; p += L
        vals = lut[st.astype(np.int64)]
        return torch.from_numpy(vals), torch.from_numpy(st.astype(np.int64))
    cpukern.encode = encode
    cpukern.pack = pack_fast


def pack_fast(states, ka, mask):
    """cpukern.pack (the ring's own new bits, MSB first in 32-bit words, each word as (low uint16, high uint16)), vectorised on [ring bit, tile]
    rows instead of per-position column writes: the original took 11 s of a 90 s tensor"""
    from rxq import cpukern
    D, S, _ = cpukern._plan(ka, mask)
    R = int(S[-1]); nw = R // 32
    sh = states.shape[:-1]
    s = np.ascontiguousarray((states.reshape(-1, 256).to("cpu", torch.int64).numpy() & 0xFFFF).T)     # [256, N]
    N = s.shape[1]
    bits = np.empty((R, N), dtype=np.uint32)
    for i in range(256):
        d = int(D[i])
        for b in range(d): bits[int(S[i]) - d + b] = (s[i] >> (d - 1 - b)) & 1
    bits = bits.reshape(nw, 32, N)
    w = np.zeros((nw, N), dtype=np.uint32)
    for p in range(32): w |= bits[:, p] << np.uint32(31 - p)
    u16 = np.empty((N, 2 * nw), dtype=np.uint16)
    u16[:, 0::2] = (w & np.uint32(0xFFFF)).T.astype(np.uint16); u16[:, 1::2] = (w >> np.uint32(16)).T.astype(np.uint16)
    return torch.from_numpy(u16.view(np.int16).reshape(*sh, 2 * nw).copy())


def wrap_quantize_exl3(Q):
    """quantize_exl3 returns (weight_q, proxy, tensors): add <chainprev> when the tensor was encoded in chains (n > 1)"""
    orig = Q.quantize_exl3
    if getattr(orig, "_w361", False): return

    def qe(*a, **k):
        STATE["prev"] = None
        r = orig(*a, **k)
        if CFG["n"] > 1 and STATE["prev"] is not None:
            P = STATE["prev"]; kt, nt = P.shape
            assert (P >= 0).all(), "chain topology incomplete"
            if a[2].get("block_order"):         # rxq.blkorder stored the tile rows back in natural order: permuted row p is natural row tidx[p]
                so = Q._rxq_blkorder
                tidx = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in so]); assert tidx.shape[0] == kt
                pr, pc = P // nt, P % nt
                Pn = np.empty_like(P); Pn[tidx] = (tidx[pr] * nt + pc).astype(np.int32)
                P = Pn
            r[2]["chainprev"] = torch.from_numpy(P.copy())
        STATE["prev"] = None
        return r
    qe._w361 = True
    Q.quantize_exl3 = qe
