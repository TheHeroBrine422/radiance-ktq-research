#!/usr/bin/env python3
"""test_stateemu346.py (dad1, GPU, hold the card lock): the patched kernel (a) with no rounding equals FLA's chunk rule (bf16-level), (b) with f16 / bf16 rounding equals a float64 naive per-token
reference that rounds the state after every token (the kernel's math), (c) magnitudes: output change from per-token f16 / bf16 state rounding on random unit-scale inputs."""
import os, sys, torch
sys.path.insert(0, os.environ.get("PYLIB", "/data/w346/pylib-fla")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fused_round346 as FR
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
torch.manual_seed(0); dev = "cuda"
B, T, H, K, V = 1, 700, 6, 128, 128
q = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16); k = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16); v = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
g = -torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.5; beta = torch.rand(B, T, H, device=dev, dtype=torch.bfloat16)
h0 = torch.randn(B, H, K, V, device=dev, dtype=torch.float32) * 0.05
def run(mode, every=1): return FR.fused_recurrent_gated_delta_rule_fwd(q=q, k=k, v=v, g=g, beta=beta, scale=K ** -0.5, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True, state_round=mode, round_every=every)
o0, h_0 = run(0); o1, h_1 = run(1); o2, h_2 = run(2)
oc, hc = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, scale=K ** -0.5, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
def rel(a, b): return float((a.float() - b.float()).norm() / b.float().norm())
print("recurrent(no round) vs FLA chunk: out", rel(o0, oc), "state", rel(h_0, hc))
def naive(rnd):
    S = h0.double().clone(); out = torch.zeros(B, T, H, V, dtype=torch.float64, device=dev)
    qq = q.double(); kk = k.double(); vv = v.double()
    qq = qq / torch.sqrt((qq * qq).sum(-1, keepdim=True) + 1e-6); kk = kk / torch.sqrt((kk * kk).sum(-1, keepdim=True) + 1e-6); qq = qq * K ** -0.5
    for t in range(T):
        S = S * torch.exp(g[:, t].double())[:, :, None, None]
        u = beta[:, t].double()[:, :, None] * (vv[:, t] - (S * kk[:, t][:, :, :, None]).sum(2))
        S = S + kk[:, t][:, :, :, None] * u[:, :, None, :]
        out[:, t] = (S * qq[:, t][:, :, :, None]).sum(2)
        if rnd is not None: S = S.to(rnd).double()
    if rnd is not None: S = S.to(rnd).double()
    return out, S
for nm, rnd, o_, h_ in (("f32", None, o0, h_0), ("f16", torch.float16, o1, h_1), ("bf16", torch.bfloat16, o2, h_2)):
    on, hn = naive(rnd); print(f"kernel {nm} vs float64 naive: out {rel(o_, on):.2e} state {rel(h_, hn):.2e}")
print("per-token state rounding, output change vs no rounding (random unit-scale inputs, T=700): f16", rel(o1, o0), " bf16", rel(o2, o0), "  state f16", rel(h_1, h_0), "bf16", rel(h_2, h_0))
