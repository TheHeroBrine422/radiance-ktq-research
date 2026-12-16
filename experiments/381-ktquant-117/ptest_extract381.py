"""ptest_extract381.py OUTDIR -- raw f32 weights for ktq_plugin_smoke from the bench pack (mkpack381.py): L7 attn_v and L39 attn_o as is, L10 gate + up stacked into one
ffn_gate_up weight."""
import os, sys
import numpy as np
from safetensors import safe_open
P, O = os.environ.get("PACK", "/data/q27/w381/pack"), sys.argv[1]
os.makedirs(O, exist_ok=True)
L = "model.language_model.layers"
with safe_open(f"{P}/ckpt/model.safetensors", "pt") as f:
    g = lambda k: f.get_tensor(k + ".weight").float().numpy()
    for name, ks in (("L7v", [f"{L}.7.self_attn.v_proj"]), ("L39o", [f"{L}.39.self_attn.o_proj"]), ("L10gu", [f"{L}.10.mlp.gate_proj", f"{L}.10.mlp.up_proj"])):
        w = np.concatenate([g(k) for k in ks], 0)
        w.tofile(f"{O}/{name}.f32"); print(name, w.shape)
