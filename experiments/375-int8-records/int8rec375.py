#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""int8rec375.py (w375, INDEX #365) -- KTQ-V1 containers with some trunk tensors as radiance's own rotated int8 records
(i8a8h: `affine codes=i8 [1x1] scale=bf16 [1x128] transform=fwht128`, what libquant's `rtn/gptq codes=i8 group=128 scale=bf16
transform=fwht128` writes), served per tensor by qwen35_ktq (keptn's radiance-ktq, branch wip/w375-int8-records), and the
dequantised-bf16 splice of the same codes to check them against.

The stock form: K rotated by the unnormalised 128-wide Walsh-Hadamard F (Sylvester order, no signs; F F = 128 I), the
1/128 carried by the scale: codes * scale ~= W F / 128 per (row, 128 of K), so W_hat = (codes * scale) F. Codes in
[-127, 127], scale bf16. The GEMM reads the activation rotated the same way (had_quant_act_i8g: x F, int8 a (row, 128)).

**Knapsack constraint (the allocation side):** a shared-input group is int8 as a whole or not at all -- attn_qg / attn_k /
attn_v (one layer), ssm_qkv / ssm_z (and ssm_ab where the container has it). attn_output, ssm_out, ffn_gate_up (one
stacked weight) and ffn_down choose alone. The head (output.weight) stays ktqi / bf16 (the plugin refuses an int8 head).
`pack` refuses an incomplete group.

Commands:
  enc OUT METHOD KEY...    METHOD rtn | gptq. KEY = checkpoint linear (model.language_model.layers.L.self_attn.q_proj, ...).
                           OUT/<KEY>.npz: codes int8 [n, k], scale uint16 (bf16 bits) [n, k / 128].
                           rtn: each group's scale the MSE-best of 0.50..1.00 x amax / 127 (libquant rule=search), RTN codes
                                (keptn's hybrid recipe); needs MODEL (bf16 checkpoint dir).
                           gptq: GPTQ over K in natural order against the rotated calib H_in (F H F, damping 0.01 x mean diag,
                                lazy 128 blocks), each group's scale picked from the updated weights when GPTQ reaches it
                                (upstream IQ8R's recipe); needs MODEL and HESS and the rxq package (w361's env361.sh).
  names                    print the container names -> checkpoint keys map for one layer pattern (help)
  pack BASE OUT ENC NAME...   OUT = BASE with each NAME (container weight, e.g. blk.3.attn_qg.weight) an int8 record from
                           ENC/<key>.npz (gate_up: gate rows then up rows; ssm_ab: a rows, b rows, zero rows to the container's height). Layout as tools/mix/radmix.cpp / w371's tower371.py:
                           BASE's pre-data region kept byte for byte, new tables appended, data from a 2 MiB section, 4 KiB
                           weights, 256 B planes. Metadata (ktq.act.*) unchanged. Written .part, then renamed.
  splice BASE OUT ENC NAME... the same entries as plain bf16 [n, k] = bf16((codes * scale) F) (f32 products and sums); an
                           ssm_ab becomes the plain pair blk.L.ssm_a / ssm_b (its a and b rows: the form qwen35_ktq serves by
                           gemm_nt beside fused layers; a plain fused ab is not served).
  transplant BASE OUT DONOR NAME...  OUT = BASE with each NAME's entry copied as stored from the container DONOR (e.g. the
                           shipped 7.00's K7 / K7.5 records into the 2.50, the mad side of a speed pair on a 16 GB card).
  extract SRC OUT NAME...  a small container holding only NAMES' entries of SRC (and SRC's tables), a donor to copy elsewhere.
  check BASE PACKED SPLICED NAME...   every other entry byte-identical (encoding, shape, planes) in both, metadata identical,
                           each int8 entry decodes to the splice's bf16 plane exactly; one JSON line.
numpy only, except `enc gptq` (torch + rxq)."""
import hashlib, json, os, re, struct, sys

import numpy as np

HDR = struct.Struct("<IIQ5Q18Q6Q")        # RadFileHeader (abi/rad_format.h), 248 bytes
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")  # RadFileEntry, 136 bytes
PLN = struct.Struct("<QQ")                # RadFilePlane
ENC_SIZE = 24 + 24 + 4 + 4 + 8 * 64      # RadEncoding
PLANE = struct.Struct("<24sII2q2q")       # RadEncPlane, 64 bytes
MAGIC, VER = 0x31444152, 2
RAD_BF16, RAD_I8 = 3, 8
ALIGN_POOL, ALIGN_UNIT, ALIGN_SUB = 2 << 20, 4096, 256
G = 128
H = ["magic", "version", "file_bytes", "arch_id", "model_name", "quant", "recipe", "created_by",
     "str_off", "str_bytes", "meta_off", "meta_count", "dir_off", "dir_count", "plane_off", "plane_count", "enc_off", "enc_count",
     "vocab_off", "vocab_bytes", "prof_off", "prof_count", "data_off", "data_bytes", "aux_vocab_off", "aux_vocab_bytes"] + \
    [f"r{i}" for i in range(6)]
E = ["name", "quantizer", "options", "enc", "rank"] + [f"s{i}" for i in range(6)] + \
    ["layer", "expert", "slot", "n_planes", "plane_first", "offset", "bytes", "x0", "x1"]

# container weight (blk.L.<w>.weight) -> checkpoint linears (model.language_model.layers.L.<...>), stacked in order
CKPT = {"attn_qg": ["self_attn.q_proj"], "attn_k": ["self_attn.k_proj"], "attn_v": ["self_attn.v_proj"],
        "attn_output": ["self_attn.o_proj"], "ssm_qkv": ["linear_attn.in_proj_qkv"], "ssm_z": ["linear_attn.in_proj_z"],
        "ssm_out": ["linear_attn.out_proj"], "ssm_ab": ["linear_attn.in_proj_a", "linear_attn.in_proj_b"],
        "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"], "ffn_down": ["mlp.down_proj"]}
GROUPS = [("attn_qg", "attn_k", "attn_v"), ("ssm_qkv", "ssm_z", "ssm_ab")]   # shared-input groups (int8 together)


def split_name(n):
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", n)
    if not m or m.group(2) not in CKPT: raise SystemExit(f"{n}: not a trunk linear this tool writes")
    return int(m.group(1)), m.group(2)


def keys_of(n):
    l, w = split_name(n)
    return [f"model.language_model.layers.{l}.{k}" for k in CKPT[w]]


def al(x, a): return (x + a - 1) // a * a


def enc_bytes(scheme, planes, transform=b""):
    """planes: [(role, dtype, block_rows, block_cols)] TILED"""
    b = scheme.ljust(24, b"\0") + transform.ljust(24, b"\0") + struct.pack("<ii", len(planes), 0)
    for role, dt, br, bc in planes:
        b += PLANE.pack(role.ljust(24, b"\0"), dt, 0, br, bc, 0, 0)
    return b.ljust(ENC_SIZE, b"\0")


I8_ENC = enc_bytes(b"affine", [(b"codes", RAD_I8, 1, 1), (b"scale", RAD_BF16, 1, G)], b"fwht128")
BF16_ENC = enc_bytes(b"plain", [(b"codes", RAD_BF16, 1, 1)])


class Rad:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.h = dict(zip(H, HDR.unpack(self.f.read(HDR.size))))
        assert self.h["magic"] == MAGIC and self.h["version"] == VER, f"{path}: not RAD2"
        self.strs = self.pread(self.h["str_off"], self.h["str_bytes"])
        D = self.pread(self.h["dir_off"], self.h["dir_count"] * ENT.size)
        self.dir = [dict(zip(E, ENT.unpack_from(D, i * ENT.size))) for i in range(self.h["dir_count"])]
        P = self.pread(self.h["plane_off"], self.h["plane_count"] * PLN.size)
        self.planes = [PLN.unpack_from(P, i * PLN.size) for i in range(self.h["plane_count"])]
        X = self.pread(self.h["enc_off"], self.h["enc_count"] * ENC_SIZE)
        self.encs = [X[i * ENC_SIZE:(i + 1) * ENC_SIZE] for i in range(self.h["enc_count"])]
        self.idx = {self.s(e["name"]): i for i, e in enumerate(self.dir)}

    def pread(self, off, n): return os.pread(self.f.fileno(), n, off)

    def s(self, off): return "" if off == 0 else self.strs[off:self.strs.index(b"\0", off)].decode()

    def name(self, e): return self.s(e["name"])

    def shape(self, e): return [e[f"s{i}"] for i in range(e["rank"])]

    def scheme(self, e): return self.encs[e["enc"]][:24].split(b"\0")[0].decode()

    def plane(self, e, p): return self.planes[e["plane_first"] + p]


# ---------------------------------------------------------------- the stock form
def fwht_rows(x):
    """x float32 [n, k]: each row's 128-blocks times the unnormalised Sylvester Hadamard (libquant fwht_inplace's order)"""
    n, k = x.shape
    v = x.reshape(n, k // G, G).copy()
    h = 1
    while h < G:
        v = v.reshape(n, k // G, G // (2 * h), 2, h)
        a, b = v[:, :, :, 0, :].copy(), v[:, :, :, 1, :].copy()
        v[:, :, :, 0, :] = a + b
        v[:, :, :, 1, :] = a - b
        h *= 2
    return v.reshape(n, k)


def bf16_round(x):
    """float32 array -> uint16 bf16 bits, round to nearest even (no NaN here)"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)


def bf16_f32(b): return (np.asarray(b).astype(np.uint32) << 16).view(np.float32)


RATIOS = np.linspace(0.5, 1.0, 26)


def group_scale(wg):
    """wg float64 [n, 128] (rotated, /128 units) -> the bf16 scale bits per row, MSE-best of RATIOS x amax / 127"""
    mx = np.maximum(np.abs(wg).max(1), 1e-30)
    best_e = np.full(mx.shape, np.inf); best = bf16_round((mx / 127).astype(np.float32))
    for r in RATIOS:
        sb = bf16_round((r * mx / 127).astype(np.float32))
        d = bf16_f32(sb).astype(np.float64)
        d = np.where(d > 0, d, 1.0)
        e = ((np.clip(np.round(wg / d[:, None]), -127, 127) * d[:, None] - wg) ** 2).sum(1)
        b = e < best_e; best_e[b] = e[b]; best[b] = sb[b]
    return best


def rtn_stock(Wr):
    n, k = Wr.shape
    codes = np.empty((n, k), np.int8); sc = np.empty((n, k // G), np.uint16)
    for g in range(k // G):
        wg = Wr[:, g * G:(g + 1) * G]
        sb = group_scale(wg); d = bf16_f32(sb).astype(np.float64); d = np.where(d > 0, d, 1.0)
        codes[:, g * G:(g + 1) * G] = np.clip(np.round(wg / d[:, None]), -127, 127).astype(np.int8)
        sc[:, g] = sb
    return codes, sc


def gptq_stock(Wr, Hr):
    import torch
    W = torch.from_numpy(Wr).double().clone(); n, k = W.shape
    H = torch.from_numpy(Hr).double().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    H += 0.01 * torch.mean(torch.diag(H)) * torch.eye(k, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = np.empty((n, k), np.int8); sc = np.empty((n, k // G), np.uint16)
    for i1 in range(0, k, G):
        i2 = i1 + G
        W1 = W[:, i1:i2].clone(); E1 = torch.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        sb = group_scale(W1.numpy()); sc[:, i1 // G] = sb
        d = torch.from_numpy(bf16_f32(sb).astype(np.float64)); d = torch.where(d > 0, d, torch.ones_like(d))
        for i in range(G):
            w = W1[:, i]
            q = torch.clamp(torch.round(w / d), -127, 127)
            codes[:, i1 + i] = q.numpy().astype(np.int8)
            e = (w - q * d) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return codes, sc


def decode(codes, sc):
    """codes int8 [n, k], scale bf16 bits [n, k/128] -> W_hat float32 [n, k] in the original basis: (codes * scale) F"""
    n, k = codes.shape
    wr = codes.astype(np.float32) * np.repeat(bf16_f32(sc), G, axis=1)
    return fwht_rows(wr)


def enc(out, method, keys):
    from safetensors import safe_open
    mdir = os.environ["MODEL"]
    idx = json.load(open(f"{mdir}/model.safetensors.index.json"))["weight_map"]
    os.makedirs(out, exist_ok=True)
    for key in keys:
        p = f"{out}/{key}.npz"
        if os.path.exists(p): continue
        with safe_open(f"{mdir}/{idx[key + '.weight']}", "pt") as f:
            W = f.get_tensor(key + ".weight").float().numpy().astype(np.float64)
        n, k = W.shape
        Wr = fwht_rows(W.astype(np.float32)).astype(np.float64) / G          # W F / 128: codes * scale target
        if method == "rtn":
            codes, sc = rtn_stock(Wr)
        elif method == "gptq":
            import torch
            from rxq import quant, qwen35
            hkey = re.sub(r"in_proj_[ab]$", "in_proj_qkv", key)   # a / b read the GDN input, as qkv / z do (rxq knows qkv)
            _, _, _, hname, _ = qwen35.locate(hkey)
            Hm = quant.hessian(f"{os.environ['HESS']}/{hname}.safetensors", hname, torch.device("cpu"))["H"].double().numpy()
            F = fwht_rows(np.eye(G, dtype=np.float32)).astype(np.float64)    # F (symmetric)
            Hr = (Hm.reshape(k, k // G, G) @ F).reshape(k, k)                # H blockdiag(F)
            Hr = (F @ Hr.reshape(k // G, G, k)).reshape(k, k)                 # blockdiag(F) H blockdiag(F) (F symmetric)
            codes, sc = gptq_stock(Wr, Hr)
        else:
            raise SystemExit(f"method {method}: rtn or gptq")
        Wh = decode(codes, sc).astype(np.float64)
        rel = float(np.sqrt(((Wh - W) ** 2).sum() / (W ** 2).sum()))
        np.savez(p + ".part.npz", codes=codes, scale=sc)
        os.replace(p + ".part.npz", p)
        print(json.dumps({"key": key, "method": method, "shape": [n, k], "rel_err": rel}), flush=True)


def load_parts(encdir, name):
    out = []
    for key in keys_of(name):
        z = np.load(f"{encdir}/{key}.npz")
        out.append((z["codes"], z["scale"]))
    return out


def load_entry(encdir, name):
    p = load_parts(encdir, name)
    return np.concatenate([c for c, _ in p], 0), np.concatenate([s for _, s in p], 0)


def check_groups(B, names):
    have = set(names)
    for n in names:
        l, w = split_name(n)
        for grp in GROUPS:
            if w in grp:
                for x in grp:
                    sib = f"blk.{l}.{x}.weight"
                    if sib in B.idx and sib not in have:
                        raise SystemExit(f"{n}: its shared-input group is int8 as a whole: add {sib}")


def rewrite(base, out, encdir, names, mode):
    """mode 'i8': int8 records; 'bf16': the dequantised splice; 'donor': the entries copied from the container `encdir`"""
    B = Rad(base)
    Dn = Rad(encdir) if mode == "donor" else None
    for n in names:
        if n not in B.idx: raise SystemExit(f"{n}: not in {base}")
    check_groups(B, names)
    strs = bytearray(B.strs)

    def intern(t):
        if not t: return 0
        k = t.encode() + b"\0"
        p = strs.find(k)
        while p > 0 and strs[p - 1] != 0: p = strs.find(k, p + 1)
        if p >= 0: return p
        p = len(strs); strs.extend(k); return p

    encs = list(B.encs)

    def enc_of(b):
        if b in encs: return encs.index(b)
        encs.append(b); return len(encs) - 1

    if mode == "i8":
        ienc, q_name = enc_of(I8_ENC), intern("rtn")
        q_opts = intern("codes=i8,group=128,scale=bf16,transform=fwht128")
    elif mode == "bf16":
        ienc, q_name, q_opts = enc_of(BF16_ENC), 0, 0
    want = set(names)
    dirs, planes, src, newdata, tail = [], [], [], {}, []
    for e in B.dir:
        d = dict(e)
        n = B.name(e)
        if n in want and mode == "donor":   # the donor's entry as it is stored (encoding, shape, planes, quantizer strings)
            de = Dn.dir[Dn.idx[n]]
            assert Dn.shape(de)[:2] == B.shape(e)[:2], f"{n}: donor {Dn.shape(de)}, base {B.shape(e)}"
            d.update({k: de[k] for k in ["rank", "s0", "s1", "s2", "s3", "s4", "s5", "n_planes", "bytes"]})
            d.update(enc=enc_of(Dn.encs[de["enc"]]), quantizer=intern(Dn.s(de["quantizer"])), options=intern(Dn.s(de["options"])))
            d["plane_first"] = len(planes)
            for p_ in range(de["n_planes"]):
                po, pn = Dn.plane(de, p_)
                planes.append([po - de["offset"], pn])
            src.append(("donor", de["offset"]))
            dirs.append(d)
            continue
        if n in want:
            codes, sc = load_entry(encdir, n)
            shp = B.shape(e)
            ab = split_name(n)[1] == "ssm_ab"
            if ab and codes.shape[0] < shp[0]:   # a | b | a's first rows again to the container's 128s (qwen35_ktq's map_rows)
                pad = shp[0] - codes.shape[0]
                codes = np.concatenate([codes, codes[:pad]], 0)
                sc = np.concatenate([sc, sc[:pad]], 0)
            R, C = codes.shape
            if ab and mode == "bf16":
                # the splice's a / b as the plain pair (blk.L.ssm_a / ssm_b, the shipped containers' other form, which qwen35_ktq
                # serves by gemm_nt beside a fused layer): this entry becomes ssm_a, ssm_b is appended
                l = split_name(n)[0]
                (ca, sa), (cb, sb_) = load_parts(encdir, n)
                for nm2, c2, s2 in ((f"blk.{l}.ssm_a.weight", ca, sa), (f"blk.{l}.ssm_b.weight", cb, sb_)):
                    d2 = dict(e) if nm2.endswith("ssm_a.weight") else dict(e)
                    r2 = c2.shape[0]
                    d2.update(name=intern(nm2), enc=ienc, rank=2, s0=r2, s1=C, s2=0, s3=0, s4=0, s5=0, quantizer=0, options=0,
                              n_planes=1, bytes=r2 * C * 2, plane_first=len(planes))
                    planes.append([0, r2 * C * 2])
                    buf = bf16_round(decode(c2, s2)).astype("<u2").tobytes()
                    if nm2.endswith("ssm_a.weight"):
                        newdata[len(dirs)] = buf; src.append(None); dirs.append(d2)
                    else:
                        tail.append((d2, buf))
                continue
            assert shp == [R, C], f"{n}: container {shp}, codes {[R, C]}"
            d.update(enc=ienc, rank=2, s0=R, s1=C, s2=0, s3=0, s4=0, s5=0, quantizer=q_name, options=q_opts)
            d["plane_first"] = len(planes)
            if mode == "i8":
                so = al(R * C, ALIGN_SUB)
                d["n_planes"], d["bytes"] = 2, so + sc.size * 2
                planes += [[0, R * C], [so, sc.size * 2]]
                buf = bytearray(d["bytes"])
                buf[:R * C] = codes.tobytes()
                buf[so:] = sc.astype("<u2").tobytes()
            else:
                d["n_planes"], d["bytes"] = 1, R * C * 2
                planes += [[0, R * C * 2]]
                buf = bf16_round(decode(codes, sc)).astype("<u2").tobytes()
            newdata[len(dirs)] = bytes(buf)
            src.append(None)
        else:
            d["plane_first"] = len(planes)
            for p in range(e["n_planes"]):
                po, pn = B.plane(e, p)
                planes.append([po - e["offset"], pn])
            src.append(e["offset"])
        dirs.append(d)
    for d2, buf in tail:   # appended entries (the splice's ssm_b): planes already listed at the end of the table
        newdata[len(dirs)] = buf; src.append(None); dirs.append(d2)
    h = dict(B.h)
    pre = B.h["data_off"]
    o = al(pre, ALIGN_SUB)
    h["str_off"], h["str_bytes"] = o, len(strs); o = al(o + len(strs), ALIGN_SUB)
    h["dir_off"], h["dir_count"] = o, len(dirs); o = al(o + len(dirs) * ENT.size, ALIGN_SUB)
    h["plane_off"], h["plane_count"] = o, len(planes); o = al(o + len(planes) * PLN.size, ALIGN_SUB)
    h["enc_off"], h["enc_count"] = o, len(encs); o = al(o + len(encs) * ENC_SIZE, ALIGN_SUB)
    h["data_off"] = al(o, ALIGN_POOL)
    cur = h["data_off"]
    for d in dirs:
        cur = al(cur, ALIGN_UNIT)
        for p in range(d["n_planes"]): planes[d["plane_first"] + p][0] += cur
        d["offset"] = cur
        cur += d["bytes"]
    h["data_bytes"] = al(cur, ALIGN_UNIT) - h["data_off"]
    h["file_bytes"] = h["data_off"] + h["data_bytes"]
    part = out + ".part"
    with open(part, "wb") as fo:
        fo.truncate(h["file_bytes"])
        fd = fo.fileno()
        copy_range(B.f.fileno(), fd, 0, 0, pre)
        os.pwrite(fd, bytes(strs), h["str_off"])
        os.pwrite(fd, b"".join(ENT.pack(*[d[k] for k in E]) for d in dirs), h["dir_off"])
        os.pwrite(fd, b"".join(PLN.pack(*p) for p in planes), h["plane_off"])
        os.pwrite(fd, b"".join(encs), h["enc_off"])
        for i, d in enumerate(dirs):
            if src[i] is None: os.pwrite(fd, newdata[i], d["offset"])
            elif isinstance(src[i], tuple): copy_range(Dn.f.fileno(), fd, src[i][1], d["offset"], d["bytes"])
            else: copy_range(B.f.fileno(), fd, src[i], d["offset"], d["bytes"])
        os.pwrite(fd, HDR.pack(*[h[k] for k in H]), 0)
        os.fsync(fd)
    os.rename(part, out)
    print(json.dumps({"out": out, "mode": mode, "entries": len(dirs), "rewritten": len(names), "file_bytes": h["file_bytes"],
                      "base_bytes": B.h["file_bytes"]}))


def extract(src, out, names):
    """a small container of `src`'s pre-data region and only NAMES' entries (the donor for `transplant` on another machine)"""
    S = Rad(src)
    keep = [S.dir[S.idx[n]] for n in names]
    h = dict(S.h)
    planes, dirs = [], []
    pre = S.h["data_off"]
    o = al(pre, ALIGN_SUB)
    h["str_off"], h["str_bytes"] = o, len(S.strs); o = al(o + len(S.strs), ALIGN_SUB)
    h["dir_off"], h["dir_count"] = o, len(keep); o = al(o + len(keep) * ENT.size, ALIGN_SUB)
    h["plane_off"] = o
    for e in keep:
        d = dict(e); d["plane_first"] = len(planes)
        for p in range(e["n_planes"]):
            po, pn = S.plane(e, p); planes.append([po - e["offset"], pn])
        dirs.append((d, e["offset"]))
    h["plane_count"] = len(planes); o = al(o + len(planes) * PLN.size, ALIGN_SUB)
    h["enc_off"], h["enc_count"] = o, len(S.encs); o = al(o + len(S.encs) * ENC_SIZE, ALIGN_SUB)
    h["data_off"] = cur = al(o, ALIGN_POOL)
    for d, _ in dirs:
        cur = al(cur, ALIGN_UNIT)
        for p in range(d["n_planes"]): planes[d["plane_first"] + p][0] += cur
        d["offset"] = cur; cur += d["bytes"]
    h["data_bytes"] = al(cur, ALIGN_UNIT) - h["data_off"]; h["file_bytes"] = h["data_off"] + h["data_bytes"]
    with open(out + ".part", "wb") as fo:
        fo.truncate(h["file_bytes"]); fd = fo.fileno()
        copy_range(S.f.fileno(), fd, 0, 0, pre)
        os.pwrite(fd, bytes(S.strs), h["str_off"])
        os.pwrite(fd, b"".join(ENT.pack(*[d[k] for k in E]) for d, _ in dirs), h["dir_off"])
        os.pwrite(fd, b"".join(PLN.pack(*p) for p in planes), h["plane_off"])
        os.pwrite(fd, b"".join(S.encs), h["enc_off"])
        for d, so in dirs: copy_range(S.f.fileno(), fd, so, d["offset"], d["bytes"])
        os.pwrite(fd, HDR.pack(*[h[k] for k in H]), 0)
    os.rename(out + ".part", out)
    print(json.dumps({"extracted": out, "entries": len(dirs), "file_bytes": h["file_bytes"]}))


def copy_range(fin, fout, src, dst, n):
    while n:
        k = os.copy_file_range(fin, fout, n, src, dst)
        if k <= 0: raise OSError("copy_file_range")
        src += k; dst += k; n -= k


def check(base, packed, spliced, names):
    B, P, S = Rad(base), Rad(packed), Rad(spliced)
    want = set(names)
    bad, same, dec_ok, b_old, b_i8, b_bf16 = [], 0, 0, 0, 0, 0
    assert [B.name(e) for e in B.dir] == [P.name(e) for e in P.dir], "packed: directory order or names differ"
    for X in (P, S): assert B.strs == X.strs[:len(B.strs)], "BASE's string blob is not a prefix"
    extra = set(S.idx) - set(B.idx)
    for n in want:
        if split_name(n)[1] == "ssm_ab": extra -= {n.replace("ssm_ab", "ssm_a"), n.replace("ssm_ab", "ssm_b")}
    assert not extra, f"splice: unexpected entries {sorted(extra)[:5]}"

    def bf16_plane(n):
        es = S.dir[S.idx[n]]
        return S.encs[es["enc"]] == BF16_ENC, S.shape(es), np.frombuffer(S.pread(*S.plane(es, 0)), dtype=np.uint16)

    for eb in B.dir:
        n = B.name(eb)
        ep = P.dir[P.idx[n]]
        if n not in want and n not in S.idx: bad.append(n); continue
        if n in want:
            co, cn = P.plane(ep, 0); so, sn = P.plane(ep, 1)
            R, C = P.shape(ep)
            codes = np.frombuffer(P.pread(co, cn), dtype=np.int8).reshape(R, C)
            sc = np.frombuffer(P.pread(so, sn), dtype=np.uint16).reshape(R, C // G)
            dec = bf16_round(decode(codes, sc))
            ok = P.encs[ep["enc"]] == I8_ENC and B.shape(eb) == [R, C]
            if split_name(n)[1] == "ssm_ab":   # the splice holds a / b as ssm_a / ssm_b (the int8 entry's first rows)
                r0 = 0
                for part in ("ssm_a", "ssm_b"):
                    pe, ps, pv = bf16_plane(n.replace("ssm_ab", part))
                    ok = ok and pe and ps[1] == C and np.array_equal(dec[r0:r0 + ps[0]].reshape(-1), pv)
                    r0 += ps[0]; b_bf16 += pv.size * 2
            else:
                pe, ps, pv = bf16_plane(n)
                ok = ok and pe and ps == [R, C] and np.array_equal(dec.reshape(-1), pv)
                b_bf16 += R * C * 2
            dec_ok += ok
            if not ok: bad.append(n)
            b_old += sum(B.plane(eb, p)[1] for p in range(eb["n_planes"])); b_i8 += cn + sn
        else:
            es = S.dir[S.idx[n]]
            okm = all(B.encs[eb["enc"]] == X.encs[ex["enc"]] and B.shape(eb) == X.shape(ex) and eb["n_planes"] == ex["n_planes"]
                      and all(hashlib.sha256(B.pread(*B.plane(eb, p))).digest() ==
                              hashlib.sha256(X.pread(*X.plane(ex, p))).digest() for p in range(eb["n_planes"]))
                      for X, ex in ((P, ep), (S, es)))
            same += okm
            if not okm: bad.append(n)
    meta = B.pread(B.h["meta_off"], B.h["meta_count"] * 24)
    meta_same = meta == P.pread(P.h["meta_off"], P.h["meta_count"] * 24) == S.pread(S.h["meta_off"], S.h["meta_count"] * 24)
    r = {"ok": not bad and meta_same and dec_ok == len(want), "int8_entries_decode_to_splice": dec_ok, "int8_entries": len(want),
         "other_entries_identical": same, "other_entries": len(B.dir) - len(want), "metadata_identical": meta_same, "bad": bad[:10],
         "bytes_base_entries": b_old, "bytes_int8_entries": b_i8, "bytes_splice_entries": b_bf16,
         "file_bytes": {"base": B.h["file_bytes"], "packed": P.h["file_bytes"], "spliced": S.h["file_bytes"]}}
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    c, a = sys.argv[1], sys.argv[2:]
    if c == "enc": enc(a[0], a[1], a[2:])
    elif c == "names": print(json.dumps({k: v for k, v in CKPT.items()}, indent=1))
    elif c == "keys": print(" ".join(k for n in a for k in keys_of(n)))
    elif c == "pack": rewrite(a[0], a[1], a[2], a[3:], "i8")
    elif c == "splice": rewrite(a[0], a[1], a[2], a[3:], "bf16")
    elif c == "transplant": rewrite(a[0], a[1], a[2], a[3:], "donor")
    elif c == "extract": extract(a[0], a[1], a[2:])
    elif c == "check": sys.exit(check(a[0], a[1], a[2], a[3:]))
    else: sys.exit(__doc__)
