#!/usr/bin/env python3
"""store481.py OUT --docs G.jsonl,GT.jsonl [--level DIR [--scales F]] [--k 2] (box2 card): residual stream and gradients of the 2B at every decoder-layer boundary.

One model is the POINT the estimate expands around: the bf16 model (no --level) or a quantized level ("student").  Per document, causal from position 0, whole document:
  h{L}.npy       L = 0..24  the residual stream entering layer L (h24 = output of layer 23)                       uint16 (bf16 bits) [T, H]
  gF{k}_{L}.npy  L = 1..24  d(sum over scored rows of NLL(y)) / d h_L, y ~ the POINT's own distribution, one draw per row and k:  E[(sum g . d)^2] = the Fisher form = 2 KL to second order
  gK_{L}.npy     L = 1..24  (student only) d(sum over scored rows of KL(bf16 || student)) / d h_L, full vocabulary, the bf16 model run next to it
  rows.json      documents, lengths, offsets, scored mask file, per-document KL of the point (student)
Backward in bf16 activations with checkpointing (vjp Model); g stored as bf16.  g at position t holds every later scored row's loss (errors at t reach them through the mixers)."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import qlinear  # noqa: E402
from ktquant_vjp.model import Model  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

MODEL = "/data/w436/model"


def u16(t): return t.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)


def forward(m, ids, leaf):
    """h at every boundary (graph kept when leaf), final-norm hidden states"""
    x = m.embed(ids); dev = x.device; cache = m.adapter.new_cache(None, 0, False)
    kw = m.adapter.layer_kwargs(m.rotary[dev], x, 0, cache); B = []
    if leaf: x = x.detach().requires_grad_(True)
    B.append(x)
    with qlinear.device_context(dev):
        for ly in m.layers:
            x = checkpoint(lambda h, _l=ly: _l(h, **kw), x, use_reentrant=False) if leaf else ly(x, **kw)
            B.append(x)
        return B, m.fnorm(x)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--docs", required=True); ap.add_argument("--level"); ap.add_argument("--scales"); ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=481); a = ap.parse_args()
    dev = torch.device(os.environ.get("W481_DEV", "cuda:0")); docs = []
    for f in a.docs.split(","): docs += [dict(json.loads(l), part=os.path.basename(f)[:-6]) for l in list(open(f))[:a.limit]]
    lens = [len(d["tokens"]) for d in docs]; off = np.concatenate([[0], np.cumsum(lens)]); T = int(off[-1])
    P = Model(MODEL, [dev], level_dir=a.level, shift_conv=True, log=lambda *x: None)
    if a.scales:
        from s481 import set_scales
        set_scales({k: q for k, q in P.qlin.items()}, a.scales)
    R = Model(MODEL, [dev], shift_conv=True, log=lambda *x: None) if a.level else None
    H, NL = P.cfg.hidden_size, len(P.layers); os.makedirs(a.out, exist_ok=True)
    names = [f"h{L:02d}" for L in range(NL + 1)] + [f"gF{k}_{L:02d}" for k in range(a.k) for L in range(1, NL + 1)] + ([f"gK_{L:02d}" for L in range(1, NL + 1)] if R else [])
    F = {n: np.lib.format.open_memmap(f"{a.out}/{n}.npy.part", mode="w+", dtype=np.uint16, shape=(T, H)) for n in names}
    scored = np.zeros(T, bool); klrow = np.zeros(T, np.float32); G = torch.Generator(device=dev).manual_seed(a.seed); t0 = time.time()
    for i, d in enumerate(docs):
        s, e = int(off[i]), int(off[i + 1]); ids = np.asarray(d["tokens"], np.int64); g = np.asarray(d["gen"], bool); j = np.nonzero(g[1:])[0]; scored[s + j] = True
        jt = torch.from_numpy(j).to(dev)
        with torch.enable_grad(): B, h = forward(P, ids, True)
        for L in range(NL + 1): F[f"h{L:02d}"][s:e] = u16(B[L][0].detach())
        if R:
            with torch.no_grad(): _, hr = forward(R, ids, False)
        hs = h[jt]; seeds = {f"F{k}": torch.zeros_like(hs) for k in range(a.k)}
        if R: seeds["K"] = torch.zeros_like(hs)
        for c in range(0, len(j), 192):                                     # d loss / d h_final by hand, chunked
            leaf = hs[c:c + 192].detach().requires_grad_(True); lp = torch.log_softmax(P.logits(leaf), -1); p = lp.detach().exp()
            for k in range(a.k):
                y = torch.multinomial(p, 1, generator=G)
                seeds[f"F{k}"][c:c + 192] = torch.autograd.grad(-lp.gather(1, y).sum(), leaf, retain_graph=True)[0]
            if R:
                with torch.no_grad(): lr = torch.log_softmax(R.logits(hr[jt[c:c + 192]]), -1)
                kl = (lr.exp() * (lr - lp)).sum(1); seeds["K"][c:c + 192] = torch.autograd.grad(kl.sum(), leaf)[0]
                klrow[s + j[c:c + 192]] = kl.detach().float().cpu().numpy()
            del leaf, lp, p
        for q, (nm, gh) in enumerate(seeds.items()):
            gr = torch.autograd.grad(hs, B[1:], grad_outputs=gh, retain_graph=q + 1 < len(seeds))
            for L in range(1, NL + 1): F[f"g{nm}_{L:02d}"][s:e] = u16(gr[L - 1][0])
            del gr
        del B, h, hs, seeds
        if i % 20 == 0: print(f"doc {i}/{len(docs)} {time.time() - t0:.0f}s", flush=True)
    for n, f in F.items(): f.flush(); os.replace(f"{a.out}/{n}.npy.part", f"{a.out}/{n}.npy")
    np.save(f"{a.out}/scored.npy", scored); np.save(f"{a.out}/klrow.npy", klrow)
    json.dump({"docs": [d["doc"] for d in docs], "category": [d["category"] for d in docs], "part": [d["part"] for d in docs], "lens": lens, "offsets": off.tolist(), "T": T, "hidden": H, "layers": NL, "k": a.k,
               "student": bool(R), "level": a.level, "scales": a.scales, "scored": int(scored.sum()), "kl": float(klrow.sum() / max(scored.sum(), 1)), "sec": time.time() - t0}, open(f"{a.out}/rows.json", "w"))
    print("stored", len(F), "arrays,", T, "rows, KL of the point", float(klrow.sum() / max(scored.sum(), 1)), f"{time.time() - t0:.0f}s")


if __name__ == "__main__": main()
