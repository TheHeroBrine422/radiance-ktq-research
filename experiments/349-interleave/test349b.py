#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""test349b.py (w349, box2 CPU, tiny random layers) -- --gdn-detach-every / --attn-detach-every: the forward equals the uncut one (same scan / attention, rounding);
the gradient from the last piece's output to the first piece's input is zero through the cut path and non-zero without the cut; the window's final GDN state
(cache.next) equals the uncut one. Run: /data/q27/venv/bin/python -I test349b.py (no PYTHONPATH: transformers' torch GDN kernels)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = [sys.argv[0]]
import torch
import qad349                                   # noqa: E402
Q = qad349.Q
from transformers.models.qwen3_5 import modeling_qwen3_5 as M     # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig     # noqa: E402

torch.manual_seed(0)
cfg = Qwen3_5TextConfig(hidden_size=64, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                        linear_conv_kernel_dim=4, num_hidden_layers=1, layer_types=["linear_attention"], num_attention_heads=4, num_key_value_heads=2, head_dim=16)
gdn = M.Qwen3_5GatedDeltaNet(cfg, 0).float()
n, C = 96, 32
x0 = torch.randn(1, n, 64)
prev = {("conv", 0): torch.randn(1, gdn.conv_dim if hasattr(gdn, "conv_dim") else 2 * 2 * 16 + 4 * 16, 3), ("rec", 0): torch.randn(1, 4, 16, 16)}


def run(cut):
    qad349.GDN_CUT[0] = cut
    x = x0.clone().requires_grad_(True); cache = Q.SegCache(dict(prev))
    y = gdn(x, cache_params=cache)
    g, = torch.autograd.grad(y[:, -C:].sum(), x)
    return y.detach(), g, cache.next


logs = []
qad349.install_gdn_cut(logs.append)
y0, g0, n0 = run(0); y1, g1, n1 = run(C)
print("GDN forward max |diff|", float((y0 - y1).abs().max()), "of max |y|", float(y0.abs().max()))
print("GDN grad from the last piece to the first piece's input: uncut", float(g0[:, :C].abs().sum()), "cut", float(g1[:, :C].abs().sum()))
print("GDN final state diff: rec", float((n0[("rec", 0)] - n1[("rec", 0)]).abs().max()), "conv", float((n0[("conv", 0)] - n1[("conv", 0)]).abs().max()))
assert float((y0 - y1).abs().max()) < 1e-4 * max(1.0, float(y0.abs().max()))
assert float(g0[:, :C].abs().sum()) > 0 and float(g1[:, :C].abs().sum()) == 0.0
assert float((n0[("rec", 0)] - n1[("rec", 0)]).abs().max()) < 1e-4 and torch.equal(n0[("conv", 0)], n1[("conv", 0)])

# attention: q [1, H, L, D], k / v [1, Hkv, P + L, D] (a carried prefix P), block-wise with the earlier keys detached
qad349.install_attn_cut(logs.append)
H, Hkv, D, P, L = 4, 2, 16, 20, 96
q = torch.randn(1, H, L, D); k = torch.randn(1, Hkv, P + L, D); v = torch.randn(1, Hkv, P + L, D)
for gqa in (False, True):
    Q.ATTN_GQA[0] = gqa; outs = []
    for cut in (0, C):
        qad349.ATTN_CUT[0] = cut
        kk, vv = k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o, _ = Q.seg_attention(None, q, kk, vv, None, scaling=D ** -0.5)
        gk, = torch.autograd.grad(o[:, -C:].sum(), kk)
        outs.append((o.detach(), gk))
    (o0, gk0), (o1, gk1) = outs
    print(f"attn gqa {gqa}: forward max |diff|", float((o0 - o1).abs().max()), "; grad into keys before the last block: uncut", float(gk0[:, :, :P + L - C].abs().sum()),
          "cut", float(gk1[:, :, :P + L - C].abs().sum()), "; in-block keys grad diff", float((gk0[:, :, P + L - C:] - gk1[:, :, P + L - C:]).abs().max()))
    assert float((o0 - o1).abs().max()) < 1e-5 and float(gk1[:, :, :P + L - C].abs().sum()) == 0.0 and float(gk0[:, :, :P + L - C].abs().sum()) > 0
print("\n".join(logs)); print("test349b: all passed")
