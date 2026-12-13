#!/usr/bin/env python3
"""#351: how much lossless coding could save on DS4.1-F's FP4 experts / FP8 tensors / E8M0 scales / FP8 engram table and on bf16 embeddings
(DS4.1-F embed / head, Qwen3.8-27B embed). Order-0 entropy, Huffman average length (a realistic static code), and context entropies for scales.
Usage: ent351.py DS_DIR Q27_DIR OUT.json  (reads safetensors directly via memmap; CPU only)"""
import json, struct, glob, sys, os, heapq, numpy as np
from collections import Counter
DS, Q27, OUT = sys.argv[1:4]
rng = np.random.default_rng(351)

def index(d):
    f = glob.glob(d + "/*.index.json")
    return json.load(open(f[0]))["weight_map"] if f else {k: os.path.basename(p) for p in glob.glob(d + "/*.safetensors") for k in hdr(p)[0]}
def hdr(p):
    with open(p, "rb") as b:
        n = struct.unpack("<Q", b.read(8))[0]; h = json.loads(b.read(n))
    return h, 8 + n
DT = {"I8": np.uint8, "U8": np.uint8, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "BF16": np.uint16}
def tensor(d, wm, k):
    p = d + "/" + wm[k]; h, off = hdr(p); t = h[k]; a, b = t["data_offsets"]
    return np.memmap(p, dtype=DT[t["dtype"]], mode="r", offset=off + a, shape=tuple(t["shape"])), t["dtype"]

def H(counts):
    c = np.asarray([v for v in counts if v > 0], float); p = c / c.sum(); return float(-(p * np.log2(p)).sum())
def huff(counts):
    c = [v for v in counts if v > 0]
    if len(c) == 1: return 1.0
    hp = [(v, i, {i: 0}) for i, v in enumerate(c)]; heapq.heapify(hp); n = len(c)
    while len(hp) > 1:
        a = heapq.heappop(hp); b = heapq.heappop(hp)
        d = {k: v + 1 for k, v in {**a[2], **b[2]}.items()}; heapq.heappush(hp, (a[0] + b[0], n, d)); n += 1
    L = hp[0][2]; tot = sum(c); return float(sum(c[i] * L[i] for i in L) / tot)
def stats(sym, nsym):
    cnt = np.bincount(sym.ravel(), minlength=nsym); return {"H": H(cnt), "huff": huff(list(cnt))}

def cond_H(x, ctx, nx, nc):
    j = np.bincount((ctx.astype(np.int64) * nx + x).ravel(), minlength=nx * nc).reshape(nc, nx)
    tot = j.sum(); h = 0.0
    for row in j:
        s = row.sum()
        if s: h += s / tot * H(row)
    return float(h)

res = {}
ds = index(DS)
L = sorted({int(k.split(".")[1]) for k in ds if k.startswith("layers.") and ".ffn.experts." in k})
layers = [L[0], L[len(L) // 3], L[2 * len(L) // 3], L[-1]]
ne = max(int(k.split(".")[4]) for k in ds if f"layers.{L[0]}.ffn.experts." in k) + 1
# FP4 experts: codes (nibbles) + E8M0 scales
cc = np.zeros(16, np.int64); sc_rows = []
for l in layers:
    for e in (0, ne // 2, ne - 1):
        for w in ("w1", "w2", "w3"):
            W, _ = tensor(DS, ds, f"layers.{l}.ffn.experts.{e}.{w}.weight"); S, _ = tensor(DS, ds, f"layers.{l}.ffn.experts.{e}.{w}.scale")
            Wn = np.asarray(W); lo = Wn & 15; hi = Wn >> 4
            cc += np.bincount(lo.ravel(), minlength=16) + np.bincount(hi.ravel(), minlength=16)
            sc_rows.append(np.asarray(S))
c = [int(v) for v in cc]
S = np.concatenate([s.ravel() for s in sc_rows]); Sc = np.bincount(S, minlength=256)
left = np.concatenate([np.concatenate([s[:, :1] * 0 + s[:, :1], s[:, :-1]], 1).ravel() for s in sc_rows])   # left neighbour (first col: itself)
up = np.concatenate([np.concatenate([s[:1], s[:-1]], 0).ravel() for s in sc_rows])
res["fp4_experts"] = {"tensors": len(sc_rows), "layers": layers, "codes_H": H(c), "codes_huff": huff(c), "code_hist": c,
    "scale_H": H(Sc), "scale_huff": huff(list(Sc)), "scale_H_given_left": cond_H(S, left, 256, 256), "scale_H_given_up": cond_H(S, up, 256, 256),
    "stored_bits_per_weight": 4 + 8 / 32}
r = res["fp4_experts"]
r["lossless_bpw_order0"] = r["codes_huff"] + r["scale_huff"] / 32
r["lossless_bpw_ctx"] = r["codes_H"] + min(r["scale_H_given_left"], r["scale_H_given_up"]) / 32

def fp8(name, X):
    X = np.asarray(X).ravel(); s = stats(X, 256); e = (X >> 3) & 15; sm = (X & 7) | ((X >> 7) << 3)
    return {"name": name, "n": int(X.size), "byte_H": s["H"], "byte_huff": s["huff"], "exp_H": H(np.bincount(e, minlength=16)),
            "exp_huff": huff(list(np.bincount(e, minlength=16))), "signmant_H": H(np.bincount(sm, minlength=16))}
res["fp8_dense"] = [fp8(k, tensor(DS, ds, k)[0]) for l in layers for k in (f"layers.{l}.ffn.shared_experts.w1.weight", f"layers.{l}.attn.wq_a.weight") if k in ds]
# engram: random rows
ek = [k for k in ds if k.endswith("engram.embed.weight")]
if ek:
    E, _ = tensor(DS, ds, ek[0]); Es, _ = tensor(DS, ds, ek[0].replace(".weight", ".scale"))
    rows = np.sort(rng.choice(E.shape[0], 200_000, replace=False))
    er = np.asarray(E[rows]); sr = np.asarray(Es[rows])
    res["engram"] = {"key": ek[0], "shape": list(E.shape), "codes": fp8("engram", er), "scale_H": H(np.bincount(sr.ravel(), minlength=256)),
                     "scale_huff": huff(list(np.bincount(sr.ravel(), minlength=256))), "scale_H_given_left": cond_H(sr[:, 1:].ravel(), sr[:, :-1].ravel(), 256, 256)}

def bf16(name, X, nrows=20000):
    X = np.asarray(X[np.sort(rng.choice(X.shape[0], min(nrows, X.shape[0]), replace=False))]).ravel()
    e = (X >> 7) & 255; ec = np.bincount(e, minlength=256)
    lo = X & 255; hi = X >> 8
    return {"name": name, "n": int(X.size), "exp_H": H(ec), "exp_huff": huff(list(ec)), "bits_dyluhn_like": 8 + huff(list(ec)),
            "bits_order0_exp": 8 + H(ec), "lowbyte_H": H(np.bincount(lo, minlength=256)), "hibyte_H": H(np.bincount(hi, minlength=256))}
res["bf16"] = [bf16("ds41f embed", tensor(DS, ds, "embed.weight")[0]), bf16("ds41f head", tensor(DS, ds, "head.weight")[0])]
q = index(Q27)
for k in q:
    if k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight"):
        res["bf16"].append(bf16("q27 " + k, tensor(Q27, q, k)[0]))
tmp = OUT + ".part"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, OUT); print(json.dumps(res, indent=1)[:6000])
