#!/usr/bin/env python3
"""stock369.py OUT KEY [KEY ...] -- the stock radiance int8 form (IQ8R / keptn's hybrid trunk: `codes=i8 group=128 scale=bf16 transform=fwht128`)
on the same tensors and the same error measure as run369's arms, for Part B's choice between a ktqi int8 codebook (our two-sided rotation, H_out LDLQ,
refit) and stock i8a8h records.

Form: W [n out, k in] times the 128-wide normalised Walsh-Hadamard along K (Sylvester order, no signs), int8 codes with one bf16 scale a (row, 128 of
K), q in [-127, 127], the scale's clip the MSE-best of ratios 0.50..1.00 of the group's max (`rule=search`).
  gptq: GPTQ over K in natural order against the rotated calib H_in (damping 0.01 x mean diag, lazy blocks of 128), the group's scale chosen from the
        updated weights when GPTQ reaches it (`dyn=1`)  -- upstream IQ8R's recipe
  rtn:  the same scales on the unmodified rotated weight -- keptn's hybrid recipe (`rtn ... rule=search`)
Error: e = W - W_hat in the original basis; per output row err = e H_in e^T and ref = w H_in w^T with the raw (undamped) calib H_in -- the rowerr
files of rxq --save-wq -- written to OUT/<arm>/wq/<key>.rowerr.npz (+ OUT/<arm>/log.jsonl), so analyze369.py reads them as arms `sgptq` / `srtn`."""
import json, os, sys, time
import numpy as np
import torch
from rxq import quant, qwen35

RATIOS = torch.linspace(0.5, 1.0, 26, dtype=torch.float64)


def had128():
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 128: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / np.sqrt(128.0)


def rot(W, Hb):
    """W [n, k] -> W . blockdiag(Hb) along k"""
    n, k = W.shape
    return (W.view(n, k // 128, 128) @ Hb).view(n, k)


def group_scale(Wg):
    """Wg [n, 128] -> bf16-rounded MSE-best step per row"""
    mx = Wg.abs().amax(1).clamp_min(1e-30)
    best_e = torch.full_like(mx, float("inf")); best = mx / 127
    for r in RATIOS:
        d = (r * mx / 127).to(torch.bfloat16).double()
        e = ((torch.clamp(torch.round(Wg / d[:, None]), -127, 127) * d[:, None] - Wg) ** 2).sum(1)
        b = e < best_e; best_e[b] = e[b]; best[b] = d[b]
    return best


def qcol(w, s): return torch.clamp(torch.round(w / s), -127, 127) * s


def gptq(W, H):
    n, k = W.shape
    W = W.clone(); Q = torch.zeros_like(W)
    H = H.clone(); dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    H += 0.01 * torch.mean(torch.diag(H)) * torch.eye(k, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, k, 128):
        i2 = i1 + 128
        W1 = W[:, i1:i2].clone(); Q1 = torch.zeros_like(W1); E1 = torch.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        s = group_scale(W1)                                     # dyn: the group's scale from the weights GPTQ has updated so far
        for i in range(128):
            w = W1[:, i]; d = Hi[i, i]
            q = qcol(w, s); Q1[:, i] = q
            e = (w - q) / d
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


def rtn(W):
    n, k = W.shape; Q = torch.empty_like(W)
    for i1 in range(0, k, 128):
        Q[:, i1:i1 + 128] = qcol(W[:, i1:i1 + 128], group_scale(W[:, i1:i1 + 128])[:, None])
    return Q


def main():
    out, keys = sys.argv[1], sys.argv[2:]
    hess, ckd = os.environ["HESS"], os.environ["MODEL"]
    ck = quant.Ckpt(ckd); Hb = had128()
    for key in keys:
        if all(os.path.exists(f"{out}/{a}/wq/{key}.rowerr.npz") for a in ("sgptq", "srtn")): continue
        t0 = time.time()
        _, _, _, hname, _ = qwen35.locate(key)
        H = quant.hessian(f"{hess}/{hname}.safetensors", hname, torch.device("cpu"))["H"].double()
        W = ck.get(key + ".weight").double()                    # [n, k]
        n, k = W.shape
        Hr = H.view(k // 128, 128, k // 128, 128)
        Hr = torch.einsum("aibj,ip,jq->apbq", Hr, Hb, Hb).reshape(k, k)       # blockdiag(Hb)^T H blockdiag(Hb)
        Wr = rot(W, Hb)
        ref = ((W @ H) * W).sum(1)
        for arm, Qr in (("srtn", lambda: rtn(Wr)), ("sgptq", lambda: gptq(Wr, Hr))):
            p = f"{out}/{arm}/wq/{key}.rowerr.npz"
            if os.path.exists(p): continue
            ta = time.time()
            Wh = rot(Qr(), Hb)                                  # Hb is symmetric orthonormal: its own inverse
            E = W - Wh
            err = ((E @ H) * E).sum(1)
            os.makedirs(f"{out}/{arm}/wq", exist_ok=True)
            np.savez(p + ".part.npz", err=err.numpy(), ref=ref.numpy()); os.replace(p + ".part.npz", p)
            with open(f"{out}/{arm}/log.jsonl", "a") as f:
                f.write(json.dumps({"key": key, "K": 8.125, "proxy_err": float(err.sum() / ref.sum()), "rxq": {"wall": round(time.time() - ta, 1)}}) + "\n")
            print(f"{key} {arm} hin {float(err.sum() / ref.sum()):.4e} {time.time() - ta:.0f}s", flush=True)
        print(f"{key} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()
