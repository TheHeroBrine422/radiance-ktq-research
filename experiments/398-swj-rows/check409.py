#!/usr/bin/env python3
"""w409 sanity checks of the converted swj_acts rows. python3 check409.py CAL_DIR ACTS_DIR LAYER [LAYER...] [--w382b DIR]
For each layer L (stem model.language_model.layers.L.post_attention.input):
  (1) the acts file == the rows file (bytes after the header), shape [stored, 5120], finite;
  (2) Gram of the rows (scaled by seen / stored) vs the run's own Hessian file (`hessian_upper`, same stem; relative Frobenius over the upper
      triangle, the diagonal alone, and the trace ratio). With a sample of N out of `seen` rows the Gram agrees to sampling noise only (every row
      kept, as in w387's check, gives 1e-7); this reports how far it is at N rows;
  (3) with --w382b DIR (w382b's `rxq.swjacts` rows of other documents, same layers 3,10,20,30,40,50): the same statistics between the two row sets:
      Gram of each normalised by its trace, relative Frobenius; per-channel second-moment correlation; row-norm median ratio.
numpy only. One JSON line a layer."""
import json, os, struct, sys
import numpy as np

def bf16(a): return (a.astype(np.uint32) << 16).view(np.float32)

def load_acts(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n).rstrip())
        e = h["acts"]; R, K = e["shape"]; dt = e["dtype"]
        f.seek(8 + n + e["data_offsets"][0])
        es = 4 if dt == "F32" else 2
        raw = np.frombuffer(f.read(R * K * es), np.uint8)
    x = raw.view(np.float32) if dt == "F32" else bf16(raw.view(np.uint16)) if dt == "BF16" else raw.view(np.float16).astype(np.float32)
    return x.reshape(R, K), h.get("__metadata__", {})

def load_hess(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n).rstrip())
        k = int(h["__metadata__"]["k"]); rows = int(h["__metadata__"]["rows"])
        t = np.frombuffer(f.read(k * (k + 1) // 2 * 4), np.float32)
    return k, rows, t.astype(np.float64)

def gram(x, bs=4096):
    k = x.shape[1]; g = np.zeros((k, k), np.float64)
    for i in range(0, x.shape[0], bs):
        c = x[i:i + bs].astype(np.float32); g += (c.T @ c)
    return g

args = sys.argv[1:]; w382b = None
if "--w382b" in args:
    i = args.index("--w382b"); w382b = args[i + 1]; del args[i:i + 2]
cal, acts, layers = args[0], args[1], [int(x) for x in args[2:]]
for L in layers:
    stem = f"model.language_model.layers.{L}.post_attention.input"
    X, md = load_acts(f"{acts}/{stem}.safetensors")
    R, K = X.shape; out = {"layer": L, "rows": R, "k": K, "meta": md, "finite": bool(np.isfinite(X).all())}
    k, hrows, tri = load_hess(f"{cal}/{stem}.safetensors"); assert k == K
    G = gram(X) * (hrows / R); iu = np.triu_indices(K)
    g = G[iu]; out["hessian_rows"] = hrows; out["seen"] = int(md.get("seen", -1))
    out["gram_vs_hessian_relfrob"] = float(np.linalg.norm(g - tri) / np.linalg.norm(tri))
    d_h = tri[np.cumsum(np.concatenate([[0], np.arange(K, 1, -1)]))]   # the diagonal of the packed upper triangle
    out["diag_vs_hessian_relfrob"] = float(np.linalg.norm(np.diag(G) - d_h) / np.linalg.norm(d_h))
    out["trace_ratio"] = float(np.trace(G) / d_h.sum())
    if w382b and os.path.exists(f"{w382b}/{stem}.safetensors"):
        Y, ymd = load_acts(f"{w382b}/{stem}.safetensors")
        GX, GY = gram(X), gram(Y); GX /= np.trace(GX); GY /= np.trace(GY)
        dx, dy = np.diag(GX), np.diag(GY)
        out["w382b"] = {"rows": int(Y.shape[0]), "gram_trace_normalised_relfrob": float(np.linalg.norm(GX - GY) / np.linalg.norm(GY)),
                        "diag_corr": float(np.corrcoef(dx, dy)[0, 1]), "log_diag_corr": float(np.corrcoef(np.log(dx + 1e-30), np.log(dy + 1e-30))[0, 1]),
                        "row_norm_median_ratio": float(np.median(np.linalg.norm(X, axis=1)) / np.median(np.linalg.norm(Y, axis=1)))}
        # same-source reference for the cross-source number: two halves of the radiance rows (disjoint slots)
        h = R // 2; A, B = gram(X[:h]), gram(X[h:2 * h]); A /= np.trace(A); B /= np.trace(B)
        out["radiance_half_vs_half_relfrob"] = float(np.linalg.norm(A - B) / np.linalg.norm(B))
    print(json.dumps(out), flush=True)
