"""c3 (on c2): lower the O3 strength of mlp.down_proj svh from 0.5 to 0.25 (svh = c2 * (c2 / root) ** -0.5); probe 4: -0.28 % on 100 held-out docs, 74 % of docs better"""
import os
import torch
from ktqar.wsp.levelio import EditableLevel


def root_level(ws):
    for p in ("/inputs/root", os.environ.get("WSP_ROOT"), ws.level.root):
        if p and os.path.exists(os.path.join(p, "model.safetensors.index.json")):
            return EditableLevel(p, ws.model_dir)
    raise RuntimeError(f"root level not found ({ws.level.root})")


def edit(ws):
    root = root_level(ws); n = 0; tot = 0.0
    for k in ws.keys:
        if "mlp.down_proj" not in k: continue
        v = ws.get_scales(k)[1]; b = root.get_scales(k)[1]
        rh = torch.where(b.abs() > 0, v / b, torch.ones_like(b)).clamp(0.5, 2.0)
        ws.set_scales(k, svh=v * rh.pow(-0.5)); n += 1; tot += float(rh.log().mean())
    print(n, "down_proj svh; mean log half-ratio", tot / max(n, 1))
