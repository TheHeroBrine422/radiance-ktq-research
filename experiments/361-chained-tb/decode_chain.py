"""decode_chain.py (w361): rxq.deq's decode with chained tail-biting. A tile's windows that start before its own ring bit 0 read the LAST bits of the
tile named by chainprev[tile] (the previous tile of the chain; a chain's first tile reads the chain's last); with chainprev[t] = t it is deq.decode_hat.
  decode_hat_chain(tr, prev, K, table)   tr int16 [kt, nt, 16 K], prev int [kt, nt] flat tile indices -> W_hat f32 [16 kt, 16 nt]
  install(deq_module, prevs)              patch deq.decode_hat so a tensor listed in prevs (key -> prev) decodes chained; Level.raw sets the current key
"""
import numpy as np
import torch


def decode_hat_chain(tr, prev, K, table, chunk=1 << 16):
    from rxq import deq
    kt, nt, words = tr.shape
    assert words == round(16 * K), (tuple(tr.shape), K)
    dev = tr.device
    nw, w0, w1, sh, salt, inv = deq.plan(K, dev)
    ka, mask = deq.ka_mask(K)
    D = np.array([ka + ((mask >> (i & 15)) & 1) for i in range(256)]); S = np.cumsum(D)
    wrap = torch.from_numpy(S - 16 < 0).to(dev)                       # windows that start before the tile's own ring bit 0
    hi_s = (sh - 32).clamp(min=0); lo_l = (32 - sh).clamp(min=0); lo_r = sh.clamp(max=31); big = sh >= 32
    u = tr.reshape(kt * nt, words).to(torch.int64) & 0xFFFF
    pv = prev.reshape(-1).to(dev).to(torch.int64)
    out = torch.empty(kt * nt, 256, dtype=torch.float32, device=dev)
    for c in range(0, kt * nt, chunk):
        t = u[c:c + chunk]; tp = u[pv[c:c + chunk]]
        w = t[:, 0::2] | (t[:, 1::2] << 16); wp = tp[:, 0::2] | (tp[:, 1::2] << 16)
        a = torch.where(wrap, wp[:, w0], w[:, w0]); b = w[:, w1]       # the first word of a wrapping window comes from the previous tile
        v = torch.where(big, a >> hi_s, (a << lo_l) | (b >> lo_r))
        st = (v & 0xFFFF) ^ salt
        out[c:c + chunk] = table[st][:, inv]
    return out.reshape(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def install(deq, prevs):
    """prevs: {key: prev tensor}. Wraps deq.decode_hat and Level.raw: Level.raw(key) records the key, the next decode_hat call uses its chain"""
    cur = [None]
    orig_raw, orig_dec = deq.Level.raw, deq.decode_hat

    def raw(self, key):
        cur[0] = key
        return orig_raw(self, key)

    def dec(tr, K, table, chunk=1 << 16):
        k, cur[0] = cur[0], None
        if k is not None and k in prevs: return decode_hat_chain(tr, prevs[k], K, table)
        return orig_dec(tr, K, table, chunk)
    deq.Level.raw = raw; deq.decode_hat = dec
