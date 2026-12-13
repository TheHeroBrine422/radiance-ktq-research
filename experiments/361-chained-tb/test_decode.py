import os, sys, torch, numpy as np
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rxq import deq
import decode_chain
torch.set_grad_enabled(False)
d, key = sys.argv[1], sys.argv[2]
f = safe_open(f"{d}/t-{key}.safetensors", "pt"); tr = f.get_tensor(f"{key}.trellis"); K = tr.shape[2] / 16
table = torch.from_numpy(deq.lut("mad"))
prev = f.get_tensor(f"{key}.chainprev") if f"{key}.chainprev" in f.keys() else torch.arange(tr.shape[0] * tr.shape[1]).view(tr.shape[:2]).int()
suh, svh = f.get_tensor(f"{key}.suh"), f.get_tensor(f"{key}.svh")
wq = safe_open(f"{d}/wq/{key}.safetensors", "pt").get_tensor("weight").float()           # (out, in) f16 -> f32
what = decode_chain.decode_hat_chain(tr, prev, K, table)
W = deq.weight  # full weight with chain: replicate deq.weight's post-decode
k, n = what.shape; H = deq.hadamard128("cpu")
w = (H @ what.reshape(k // 128, 128, n)).reshape(k, n); w *= suh.float()[:, None]; w = (w.reshape(k, n // 128, 128) @ H).reshape(k, n); w *= svh.float()[None, :]
w = w.T
print("chained decode vs quantizer wq rel:", float(((w - wq) ** 2).sum() / (wq ** 2).sum()), " standard decode (no chain) vs wq rel:",
      float(((deq.weight(tr, suh, svh, K, table).T - wq) ** 2).sum() / (wq ** 2).sum()))
