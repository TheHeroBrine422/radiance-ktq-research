# SPDX-License-Identifier: GPL-3.0-or-later
"""synth.py OUT N K: a synthetic tensor [N, K] with a structured Hessian and output Hessian, in the tool's input layout (benchmarks)."""
import sys, json, struct, numpy as np, os
out, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def st(path, tensors, meta=None):
    h, off, blobs = {}, 0, []
    if meta: h["__metadata__"] = meta
    for name, (dt, a) in tensors.items():
        b = a.tobytes(); h[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    j = json.dumps(h, separators=(",", ":")).encode()
    with open(path, "wb") as f: f.write(struct.pack("<Q", len(j)) + j + b"".join(blobs))
for d in ("ckpt", "hess", "hout"): os.makedirs(f"{out}/{d}", exist_ok=True)
r = np.random.default_rng(1)
w = (r.standard_normal((n, k)) * 0.02).astype(np.float32)
x = r.standard_normal((4 * k, k)).astype(np.float32) / np.sqrt(1 + np.arange(k, dtype=np.float32))
x = x @ np.linalg.qr(r.standard_normal((k, k)))[0].astype(np.float32)
H = x.T @ x
st(f"{out}/ckpt/m.safetensors", {"t.weight": ("F32", w)})
json.dump({"weight_map": {"t.weight": "m.safetensors"}}, open(f"{out}/ckpt/model.safetensors.index.json", "w"))
st(f"{out}/hess/h.safetensors", {"hessian_upper": ("F32", H[np.triu_indices(k)].astype(np.float32))}, {"k": str(k), "rows": str(len(x))})
st(f"{out}/hout/t.safetensors", {"hout_diag": ("F32", (r.random(n) + 0.2).astype(np.float32))})
