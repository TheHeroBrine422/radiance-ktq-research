"""check_ctl.py SHIPPED_SHARD KEY OUTDIR [KEY..] -- the control arm (CPU, n = 1) against the shipped tensor of the 2.50 pick: identical code fraction,
plain / H_in-weighted decode error vs the bf16 original (the 'hproxy' = tr(dW H dW^T) / tr(W H W^T) the proxy logs use), decode difference."""
import json, math, os, sys
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "pipeline"))
if os.environ.get("RXQ_PIPE"): sys.path.insert(0, os.environ["RXQ_PIPE"])
from rxq import deq, quant, qwen35
torch.set_grad_enabled(False)
shard, outdir = sys.argv[1], sys.argv[2]; keys = sys.argv[3:]
MODEL = os.environ.get("MODEL", "/data/models/qwen38-27b-bf16"); HESS = os.environ.get("HESS", "/data/challenge/hessians/calib")
ck = quant.Ckpt(MODEL); table = torch.from_numpy(deq.lut("mad"))
res = {}
for key in keys:
    f = safe_open(shard, "pt")
    tr, suh, svh = f.get_tensor(f"{key}.trellis"), f.get_tensor(f"{key}.suh"), f.get_tensor(f"{key}.svh")
    K = tr.shape[2] / 16
    w0 = ck.get(key + ".weight").float()                      # (out, in)
    shipped = deq.weight(tr, suh, svh, K, table).T            # (out, in) f32
    mine = safe_open(f"{outdir}/t-{key}.safetensors", "pt")
    tr2 = mine.get_tensor(f"{key}.trellis"); s2, v2 = mine.get_tensor(f"{key}.suh"), mine.get_tensor(f"{key}.svh")
    ctl = deq.weight(tr2, s2, v2, K, table).T
    wq = safe_open(f"{outdir}/wq/{key}.safetensors", "pt").get_tensor("weight").float()
    l, gi, j, hname, gkeys = qwen35.locate(key)
    H = quant.hessian(f"{HESS}/{hname}.safetensors", hname, torch.device("cpu"))["H"]
    def hp(W):
        E = (w0 - W).T.contiguous(); R = w0.T.contiguous()
        return float((E * (H @ E)).sum() / (R * (H @ R)).sum())
    r = {"K": K, "tiles": int(tr.shape[0] * tr.shape[1]), "trellis_words_identical": float((tr == tr2).float().mean()),
         "suh_identical": bool(torch.equal(suh, s2)), "svh_identical": bool(torch.equal(svh, v2)),
         "plain_err_shipped": float(((shipped - w0) ** 2).sum() / (w0 ** 2).sum()), "plain_err_ctl": float(((ctl - w0) ** 2).sum() / (w0 ** 2).sum()),
         "hproxy_shipped": hp(shipped), "hproxy_ctl": hp(ctl), "ctl_vs_shipped_rel": float(((ctl - shipped) ** 2).sum() / (shipped ** 2).sum()),
         "wq_vs_ctl_decode_rel": float(((wq - ctl) ** 2).sum() / (ctl ** 2).sum())}
    # per-tile code agreement: states of both records
    res[key] = r; print(json.dumps({key.split("layers.")[1]: r}), flush=True)
json.dump(res, open(f"{outdir}/check_ctl.json", "w"), indent=1)
