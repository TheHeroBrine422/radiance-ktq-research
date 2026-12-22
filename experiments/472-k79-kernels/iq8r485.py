#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""iq8r485.py (#472) -- KTQ-V1 containers with single trunk tensors as stock IQ8R records and / or another activation mode, for qwen35_ktq's mixed groups.
IQ8R as libquant writes it (`rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym rule=search`): codes i8 [n, k], u8 [n, k / 256], bf16 [n];
served at bf16(u8 * s2).  W_hat = (codes * scale) F, F the unnormalised 128-wide Walsh-Hadamard.
  enc OUT NAME...                 RTN codes of the container weights NAME (blk.L.attn_qg.weight ...) from $MODEL (the bf16 checkpoint) -> OUT/NAME.npz
  mix BASE OUT ENC ITEM...        OUT = BASE with ITEMs: NAME=iq8r | NAME=bf16 (the dequantised splice of the same codes) | NAME=f16 (the record kept, its act key set to f16)
Everything else is copied as stored.  No group rule: any member alone.  Uses int8rec375.py (#365) for the container format; it must lie beside this file or on $INT8REC."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("INT8REC", os.path.dirname(os.path.abspath(__file__))))
from int8rec375 import *
W = 256
IQ_ENC = enc_bytes(b"affine", [(b"codes", RAD_I8, 1, 1), (b"scale", 9, 1, W), (b"scale.1", RAD_BF16, 1, 0)], b"fwht128")   # 9 = RAD_U8
def eff(u, s2): return bf16_f32(bf16_round(u.astype(np.float32) * bf16_f32(s2)[:, None]))
def iq_enc(Wr):
    n, k = Wr.shape; g = k // W; B = Wr.reshape(n, g, W).astype(np.float32); mx = np.maximum(np.abs(B).max(2), 1e-30)
    s2 = bf16_round(mx.max(1) / 127 / 255); u0 = mx / 127 / bf16_f32(s2)[:, None]; best = np.full((n, g), np.inf, np.float32); U = np.ones((n, g), np.uint8)
    for r in np.linspace(0.5, 1.0, 26):
        u = np.clip(np.round(u0 * r), 1, 255).astype(np.uint8); d = eff(u, s2)[:, :, None]; e = ((np.clip(np.round(B / d), -127, 127) * d - B) ** 2).sum(2); m = e < best; best[m] = e[m]; U[m] = u[m]
    return np.clip(np.round(B / eff(U, s2)[:, :, None]), -127, 127).astype(np.int8).reshape(n, k), U, s2
def iq_dec(c, u, s2): return fwht_rows(c.astype(np.float32) * np.repeat(eff(u, s2), W, axis=1))
def enc(out, names):
    from safetensors import safe_open
    m = os.environ["MODEL"]; ix = json.load(open(f"{m}/model.safetensors.index.json"))["weight_map"]; os.makedirs(out, exist_ok=True)
    for n in names:
        p = f"{out}/{n}.npz"
        if os.path.exists(p): continue
        X = []
        for key in keys_of(n):
            with safe_open(f"{m}/{ix[key + '.weight']}", "pt") as f: X.append(f.get_tensor(key + ".weight").float().numpy())
        X = np.concatenate(X); c, u, s = [], [], []
        for i in range(0, len(X), 1024): a = iq_enc(fwht_rows(X[i:i + 1024]) / G); c.append(a[0]); u.append(a[1]); s.append(a[2])
        c, u, s = map(np.concatenate, (c, u, s)); r = float(np.linalg.norm(iq_dec(c, u, s) - X) / np.linalg.norm(X))
        np.savez(p + ".part.npz", codes=c, u=u, s2=s); os.replace(p + ".part.npz", p); print(json.dumps({"name": n, "shape": X.shape, "rel_err": r, "eff_bits": -np.log2(r)}), flush=True)
def mix(base, out, ed, items):
    B = Rad(base); it = dict(x.split("=") for x in items); S = bytearray(B.strs)
    def intern(t):
        k = t.encode() + b"\0"; p = S.find(b"\0" + k)
        if p >= 0: return p + 1
        S.extend(k); return len(S) - len(k)
    encs = list(B.encs); eo = lambda b: encs.index(b) if b in encs else (encs.append(b), len(encs) - 1)[1]
    M = bytearray(B.pread(B.h["meta_off"], B.h["meta_count"] * 24)); acts = {}
    for i in range(B.h["meta_count"]):
        k, ty, _, v = struct.unpack_from("<QIIQ", M, 24 * i); k = B.s(k)
        if k.startswith(("exl3.act.", "ktq.act.")): acts[k.split(".act.", 1)[1]] = (i, B.s(v))
    dirs, planes, new, done = [], [], {}, []
    for e in B.dir:
        d = dict(e); n = B.name(e); t = it.get(n); d["plane_first"] = len(planes)
        if t in ("iq8r", "bf16"):
            z = np.load(f"{ed}/{n}.npz"); c, u, s = z["codes"], z["u"], z["s2"]; R, C = c.shape; assert B.shape(e) == [R, C], (n, B.shape(e), c.shape)
            if t == "iq8r":
                a = al(R * C, ALIGN_SUB); b = al(a + u.size, ALIGN_SUB); buf = bytearray(b + 2 * R); buf[:R * C] = c.tobytes(); buf[a:a + u.size] = u.tobytes(); buf[b:] = s.astype("<u2").tobytes()
                pl = [[0, R * C], [a, u.size], [b, 2 * R]]; d.update(enc=eo(IQ_ENC), quantizer=intern("rtn"), options=intern("codes=i8,group=256,scale=u8,scale2=bf16,block2=1x*,transform=fwht128"))
            else: buf = bf16_round(iq_dec(c, u, s)).astype("<u2").tobytes(); pl = [[0, len(buf)]]; d.update(enc=eo(BF16_ENC), quantizer=0, options=0)
            planes += pl; d.update(rank=2, s0=R, s1=C, s2=0, s3=0, s4=0, s5=0, n_planes=len(pl), bytes=len(buf)); new[len(dirs)] = bytes(buf); done.append(n)
        else:
            planes += [[po - e["offset"], pn] for po, pn in (B.plane(e, p) for p in range(e["n_planes"]))]
            if t == "f16":
                assert acts.get(n, (0, "f16"))[1] != "f16", f"{n}: already f16"; struct.pack_into("<Q", M, 24 * acts[n][0] + 16, intern("f16")); done.append(n)
            elif t: raise SystemExit(f"{n}={t}?")
        dirs.append(d)
    assert sorted(done) == sorted(it), set(it) - set(done)
    h = dict(B.h); pre = B.h["data_off"]; o = al(pre, ALIGN_SUB)
    for k, cnt, b in (("str", len(S), len(S)), ("meta", h["meta_count"], len(M)), ("dir", len(dirs), len(dirs) * ENT.size), ("plane", len(planes), len(planes) * PLN.size), ("enc", len(encs), len(encs) * ENC_SIZE)):
        h[k + "_off"] = o; h["str_bytes" if k == "str" else k + "_count"] = cnt; o = al(o + b, ALIGN_SUB)
    src = [e["offset"] for e in B.dir]; cur = h["data_off"] = al(o, ALIGN_POOL)
    for d in dirs:
        cur = al(cur, ALIGN_UNIT)
        for p in range(d["n_planes"]): planes[d["plane_first"] + p][0] += cur
        d["offset"] = cur; cur += d["bytes"]
    h["data_bytes"] = al(cur, ALIGN_UNIT) - h["data_off"]; h["file_bytes"] = h["data_off"] + h["data_bytes"]
    with open(out + ".part", "wb") as fo:
        fd = fo.fileno(); fo.truncate(h["file_bytes"]); copy_range(B.f.fileno(), fd, 0, 0, pre); os.pwrite(fd, bytes(S), h["str_off"]); os.pwrite(fd, bytes(M), h["meta_off"])
        os.pwrite(fd, b"".join(ENT.pack(*[d[k] for k in E]) for d in dirs), h["dir_off"]); os.pwrite(fd, b"".join(PLN.pack(*p) for p in planes), h["plane_off"]); os.pwrite(fd, b"".join(encs), h["enc_off"])
        for i, d in enumerate(dirs):
            if i in new: os.pwrite(fd, new[i], d["offset"])
            else: copy_range(B.f.fileno(), fd, src[i], d["offset"], d["bytes"])
        os.pwrite(fd, HDR.pack(*[h[k] for k in H]), 0); os.fsync(fd)
    os.rename(out + ".part", out); print(json.dumps({"out": out, "items": it, "file_bytes": h["file_bytes"], "base_bytes": B.h["file_bytes"]}))
def acts(base):
    B = Rad(base); M = B.pread(B.h["meta_off"], B.h["meta_count"] * 24); c = {}
    for i in range(B.h["meta_count"]):
        k, ty, _, v = struct.unpack_from("<QIIQ", M, 24 * i); k = B.s(k)
        if ".act." in k: c.setdefault((re.sub(r"blk\.\d+\.", "", k.split(".act.")[1]), B.s(v)), []).append(1)
    print({k: len(v) for k, v in c.items()}, sorted(B.idx)[:14])
if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    enc(a[0], a[1:]) if c == "enc" else mix(a[0], a[1], a[2], a[3:]) if c == "mix" else acts(a[0]) if c == "acts" else sys.exit(__doc__)
