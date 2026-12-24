#!/usr/bin/env python3
"""klg481.py STORE_A SPECS.json NAMES OUTDIR [--budget S] (box2 card): real KL of levels on the gradient documents themselves (teacher = store A's final hidden states), so that an estimate and the KL can be compared document by document.
Diagnosis only: these documents judge nothing.  OUTDIR/<name>.npy = KL per position (f32, 0 where not scored)."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import qlinear  # noqa: E402
from ktquant_vjp.model import Model  # noqa: E402
from s481 import DEV, MIX, MLP, MODEL, Stack, bf  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("specs"); ap.add_argument("names"); ap.add_argument("out"); ap.add_argument("--docs", required=True); ap.add_argument("--budget", type=float, default=1200); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); R = json.load(open(f"{a.store}/rows.json")); off = R["offsets"]; sc = np.load(f"{a.store}/scored.npy"); S = {s["name"]: s for f in a.specs.split(",") for s in json.load(open(f))}; docs = []
    for f in a.docs.split(","): docs += [json.loads(l)["tokens"] for l in open(f)]
    assert [len(d) for d in docs] == R["lens"]; todo = [n for n in a.names.split(",") if n in S and not os.path.exists(f"{a.out}/{n}.npy")]; t0 = time.time()
    m = Model(MODEL, [DEV], shift_conv=True, log=lambda *x: None); hT = np.load(f"{a.store}/h{R['layers']:02d}.npy", mmap_mode="r")
    for n in todo:
        if time.time() - t0 > a.budget: print("budget used"); sys.exit(3)
        st = Stack(S[n]); t = time.time()
        for L in range(m.NL):
            for s in MIX[m.layer_types[L]] + MLP:
                k = f"{m.L}.{L}.{s}"; q = qlinear.QLinear(k, st.raw(k), st.codebook, st.table(), DEV); q.to(DEV); p, x = s.rsplit(".", 1); setattr(m.layers[L].get_submodule(p), x, q)
        kl = np.zeros(R["T"], np.float32)
        for i, d in enumerate(docs):
            s, e = off[i], off[i + 1]; h, _ = m.run(np.asarray(d, np.int64), 0, None, ckpt=False); j = np.nonzero(sc[s:e])[0]
            with qlinear.device_context(DEV): ht = m.fnorm(bf(hT[s:e])[None])[0]
            for c in range(0, len(j), 256):
                jj = torch.from_numpy(j[c:c + 256]).to(DEV); lp, lq = torch.log_softmax(m.logits(ht[jj]), -1), torch.log_softmax(m.logits(h[jj]), -1); kl[s + j[c:c + 256]] = (lp.exp() * (lp - lq)).sum(1).cpu().numpy()
        np.save(f"{a.out}/{n}.npy.part.npy", kl); os.replace(f"{a.out}/{n}.npy.part.npy", f"{a.out}/{n}.npy"); print(n, float(kl.sum() / sc.sum()), f"{time.time() - t:.0f}s", flush=True)


main()
