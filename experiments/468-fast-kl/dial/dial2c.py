#!/usr/bin/env python3
"""dial2c.py OUT.npz --docs a.jsonl[:gen2],.. --map MAPS.json:NAME [--kl-only] (box2, one card): dial2b.py's per-tensor error dial at ANY mix of w480's levels (exact-KL gradient only, no sampled labels), KL per scored position kept.
`:gen2` after a file = its mask without empty think blocks.  OUT: keys, K[tensor, doc] = s_i, kl, rows, part, source, doc, klpos / posdoc / pos (predicted token).  Restartable (OUT.ck.npz every 20 documents), exit 75 = time is up."""
import argparse, json, os, sys, time
import numpy as np
import torch
from dial2b import BF, MODEL, Dial
from ktquant_vjp import levels, qlinear
from ktquant_vjp.model import Model
from store481 import forward
W = "/hero/q27/w480"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--docs", required=True); ap.add_argument("--map"); ap.add_argument("--src", help="{tensor key: level directory}: these codes instead of the seed-0 level of a map"); ap.add_argument("--kl-only", action="store_true"); ap.add_argument("--budget", type=float, default=1200); ap.add_argument("--offload", action="store_true"); ap.add_argument("--limit", type=int); a = ap.parse_args()
    dev = torch.device("cuda:0"); t0 = time.time(); docs = []
    for f in a.docs.split(","):
        f, _, g = f.partition(":"); docs += [dict(d, gen=d[g or "gen"]) for d in map(json.loads, list(open(f))[:a.limit])]
    mf, mn = a.map.rsplit(":", 1); m = json.load(open(mf))["maps"][mn]; un = json.load(open("/hero/q27/w481/dial/price.json"))["units"]; K = {k: m[u["name"]] for u in un for k in u["keys"]}; src = json.load(open(a.src)) if a.src else {k: f"{W}/levels/K{K[k]:g}" for k in K}
    P = Model(MODEL, [dev], level_dir=f"{W}/levels/K2.5", shift_conv=True, log=lambda *x: None); R = Model(MODEL, [dev], shift_conv=True, log=lambda *x: None); keys = sorted(P.qlin); assert len(keys) == 150 and set(keys) == set(K); L = {}
    for i, k in enumerate(keys):
        n, sub = k.split("layers.")[1].split(".", 1); q = P.qlin[k]
        if src[k] != f"{W}/levels/K2.5":
            d = src[k]; L.setdefault(d, levels.Level(d, "cpu")); q = qlinear.QLinear(k, L[d].raw(k), L[d].codebook, L[d].table_on(dev), dev); q.to(dev); assert q.K == K[k]
        w = R.layers[int(n)].get_submodule(sub); assert w.bias is None and w.weight.dtype == BF; p, x = sub.rsplit(".", 1); setattr(P.layers[int(n)].get_submodule(p), x, q if a.kl_only else Dial(q, w.weight, i))
    N, T = len(docs), len(keys); O = {"K": np.zeros((T, N)), "kl": np.zeros(N), "rows": np.zeros(N, np.int64)}; pos = []; start = 0; ck = a.out + ".ck.npz"
    if os.path.exists(ck): z = np.load(ck, allow_pickle=True); start = int(z["next"]); [O[k].__setitem__(..., z[k]) for k in O]; pos = [x for x in np.split(z["klpos"], np.cumsum(O["rows"][:start])[:-1])] if start else []; print("resume at", start)
    def dump(p, **x): np.savez(p + ".part.npz", **O, klpos=np.concatenate(pos) if pos else np.zeros(0, np.float32), **x); os.replace(p + ".part.npz", p)
    for n in ([] if start else [-1]) + list(range(start, N)):       # -1: the longest document once, for memory; nothing is kept of it
        probe = n < 0; n = max(range(N), key=lambda i: len(docs[i]["tokens"])) if probe else n
        if time.time() - t0 > a.budget: dump(ck, next=n); print("budget used at document", n); sys.exit(75)
        ids = np.asarray(docs[n]["tokens"], np.int64); j = torch.from_numpy(np.nonzero(np.asarray(docs[n]["gen"], bool)[1:])[0]).to(dev); Dial.col = "K"; Dial.acc = {"K": (torch.zeros(T, dtype=torch.float64, device=dev), torch.zeros(T, dtype=torch.float64, device=dev))}
        Dial.live, Dial.host = not a.kl_only, a.offload and len(ids) > 4096
        with torch.set_grad_enabled(not a.kl_only): B, h = forward(P, ids, not a.kl_only)
        Dial.live = False
        with torch.no_grad(): _, hr = forward(R, ids, False)
        hs = h[j]; S = torch.zeros_like(hs); kp = []
        for c in range(0, len(j), 192):
            leaf = hs[c:c + 192].detach().requires_grad_(not a.kl_only); lp = torch.log_softmax(P.logits(leaf), -1)
            with torch.no_grad(): lr = torch.log_softmax(R.logits(hr[j[c:c + 192]]), -1)
            q = (lr.exp() * (lr - lp)).sum(1); kp.append(q.detach().float().cpu().numpy())
            if not a.kl_only: S[c:c + 192] = torch.autograd.grad(q.sum(), leaf)[0]
        if not a.kl_only: torch.autograd.grad(hs, B[0], grad_outputs=S)
        if probe: print(f"probe: {len(ids)} tokens, {len(j)} scored, KL {np.concatenate(kp).sum():.3f}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, {time.time() - t0:.0f}s", flush=True); del B, h, hs, hr; continue
        if not a.kl_only: O["K"][:, n] = Dial.acc["K"][0].cpu().numpy()
        kp = np.concatenate(kp); pos.append(kp); O["kl"][n], O["rows"][n] = float(kp.astype(np.float64).sum()), len(j); del B, h, hs, hr
        if n % 20 == 19: dump(ck, next=n + 1); print(f"doc {n + 1}/{N} {time.time() - t0:.0f}s, half sum / KL so far {O['K'].sum() / 2 / O['kl'].sum():.3f}", flush=True)
    g = [np.nonzero(np.asarray(d["gen"], bool)[1:])[0] + 1 for d in docs]; dump(a.out, keys=np.array(keys), pos=np.concatenate(g), posdoc=np.concatenate([np.full(len(x), i) for i, x in enumerate(g)]), part=np.array([d["part"] for d in docs]), source=np.array([d["source"] for d in docs]), doc=np.array([str(d["doc"]) for d in docs]), mapname=mn)
    if os.path.exists(ck): os.remove(ck)
    print(f"done {N} documents {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__": main()
