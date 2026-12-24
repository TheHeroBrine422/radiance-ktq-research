#!/usr/bin/env python3
"""dial27.py OUT.npz --docs a.jsonl --map MAP.json --units UNITS.json --levels FMT --work DIR [--model DIR] [--limit N] (one card, any model size): the per-matrix error dial (dial2c.py) with a few layers on the card at a time.
s_i = d KL / d t_i = sum over all positions of g_i . (y_q,i - W_i x), g_i = gradient of the summed exact KL(bf16 || mix) of the scored rows, x = the mix's own input.  One matrix sum per document.

  forward   layer by layer, bf16 and mix together (the layer is loaded once); the mix's state is written to WORK every SEG layers
  seeds     d KL / d last state
  backward  SEG layers at a time from the top: load, run them again from the written state, then layer by layer d KL / d input, every matrix wrapped in dial2b's Dial
FMT = level directory with {K} (2.5) or {C} (250): the uniform levels MAP picks from.  MAP {unit: K}, UNITS [{name, keys}].
Restartable: a finished forward and every finished segment are kept in WORK (deleted at the end); exit 75 = time is up.
OUT: keys, K[matrix, document] = s_i, kl, rows, tokens, doc, klpos (per scored row), posdoc, pos."""
import argparse, json, os, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
os.environ.setdefault("KTQAR_VJP", "/data/w400/vjp"); sys.path.insert(0, os.environ["KTQAR_VJP"])
from ktquant_vjp import levels, qlinear  # noqa: E402
from dial2b import Dial  # noqa: E402
from s481 import DEV, MIX, MLP  # noqa: E402
from stream481 import BF, Net, np16, save, t16  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); [ap.add_argument(f"--{x}", required=True) for x in ("docs", "map", "units", "levels", "work")]; ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16"); ap.add_argument("--limit", type=int); ap.add_argument("--seg", type=int, default=8); ap.add_argument("--budget", type=float, default=1500)
    a = ap.parse_args(); t0 = time.time(); W = a.work; os.makedirs(W, exist_ok=True); docs = [json.loads(l) for l in open(a.docs)][:a.limit]; m = json.load(open(a.map)); K = {k: m[u["name"]] for u in json.load(open(a.units))["units"] for k in u["keys"]}
    off = np.concatenate([[0], np.cumsum([len(d["tokens"]) for d in docs])]); T, N = int(off[-1]), len(docs); net = Net(a.model); NL = net.NL; keys = [f"{net.P}layers.{L}.{s}" for L in range(NL) for s in MIX[net.types[L]] + MLP]; assert set(keys) == set(K), (len(keys), len(K)); ix = {k: i for i, k in enumerate(keys)}; LV = {}; tab = {}
    def out_of_time(x): print(f"time is up at {x}, {time.time() - t0:.0f}s"); sys.exit(75)
    late = lambda: time.time() - t0 > a.budget or os.path.exists(os.environ.get("LABQ_YIELD", "/nonexistent"))
    def mods(L):
        o = {}
        for s in MIX[net.types[L]] + MLP:
            k = f"{net.P}layers.{L}.{s}"; d = a.levels.format(K=f"{K[k]:g}", C=f"{100 * K[k]:.0f}")
            if d not in LV: LV[d] = levels.Level(d, "cpu", codebook=None if os.path.exists(f"{d}/stamp.json") else "mad"); tab[d] = LV[d].table_on(DEV)
            q = qlinear.QLinear(k, LV[d].raw(k), LV[d].codebook, tab[d], DEV); q.to(DEV); assert q.K == K[k], (k, q.K); o[s] = q
        return o
    def put(ly, o): [setattr(ly.get_submodule(s.rsplit(".", 1)[0]), s.rsplit(".", 1)[1], q) for s, q in o.items()]
    if not os.path.exists(f"{W}/seed.npy"):                                    # forward, seeds
        E = net.get([k for k in net.wm if k.endswith("embed_tokens.weight")], ""); E = next(iter(E.values())); h = E[torch.from_numpy(np.concatenate([d["tokens"] for d in docs])).to(DEV)].to(BF); del E; r = h.clone()
        with torch.no_grad(), qlinear.device_context(DEV):
            for L in range(NL):
                if late(): out_of_time(f"forward layer {L} (starts over)")
                if L % a.seg == 0: save(f"{W}/h{L:02d}.npy", np16(h))
                ly = net.layer(L); o = mods(L)
                for i in range(N): x = r[off[i]:off[i + 1]][None]; r[off[i]:off[i + 1]] = ly(x, **net.kw(x))[0]
                put(ly, o)
                for i in range(N): x = h[off[i]:off[i + 1]][None]; h[off[i]:off[i + 1]] = ly(x, **net.kw(x))[0]
                del ly, o
        torch.cuda.empty_cache(); print(f"forward {time.time() - t0:.0f}s", flush=True); norm, head = net.tail(); g = torch.zeros_like(h); kp, pd, pp = [], [], []
        for i, d in enumerate(docs):
            j = np.nonzero(np.asarray(d["gen"], bool)[1:])[0]; pd.append(np.full(len(j), i)); pp.append(j + 1); J = torch.from_numpy(j).to(DEV) + int(off[i])
            for c in range(0, len(J), 128):
                k = J[c:c + 128]; leaf = h[k].detach().requires_grad_(True); lp = torch.log_softmax(F.linear(norm(leaf), head).float(), -1)
                with torch.no_grad(): lr = torch.log_softmax(F.linear(norm(r[k]), head).float(), -1)
                q = (lr.exp() * (lr - lp)).sum(1); g[k] = torch.autograd.grad(q.sum(), leaf)[0].to(BF); kp.append(q.detach().float().cpu().numpy())
        np.savez(f"{W}/kl.npz", klpos=np.concatenate(kp), posdoc=np.concatenate(pd), pos=np.concatenate(pp)); save(f"{W}/seed.npy", np16(g)); del h, r, g, norm, head; torch.cuda.empty_cache(); print(f"seeds {time.time() - t0:.0f}s, KL a row {np.concatenate(kp).mean():.5f}", flush=True)
    S = np.zeros((len(keys), N)); top = NL; g = None
    for L in range((NL - 1) // a.seg * a.seg, -1, -a.seg):                     # finished segments: sums and the gradient below them
        if os.path.exists(f"{W}/s{L:02d}.npz"): z = np.load(f"{W}/s{L:02d}.npz"); S[z["i"]] = z["S"]; top = L; g = z["g"]
    if top: g = t16(np.load(f"{W}/seed.npy") if g is None else g); Dial.col = "K"
    while top:
        if late(): out_of_time(f"backward below layer {top}")
        lo = (top - 1) // a.seg * a.seg; h = [t16(np.load(f"{W}/h{lo:02d}.npy"))]; LY = []
        for L in range(lo, top):
            ly = net.layer(L); o = mods(L); put(ly, {s: Dial(q, ly.get_submodule(s).weight, n) for n, (s, q) in enumerate(o.items())}); LY.append(ly)
            if L + 1 < top:
                Dial.live = False; y = torch.empty_like(h[-1])
                with torch.no_grad(), qlinear.device_context(DEV):
                    for i in range(N): x = h[-1][off[i]:off[i + 1]][None]; y[off[i]:off[i + 1]] = ly(x, **net.kw(x))[0]
                h.append(y)
        done = []
        for L in range(top - 1, lo - 1, -1):
            ly, x0 = LY.pop(), h.pop(); sub = MIX[net.types[L]] + MLP; g2 = torch.empty_like(g)
            for i in range(N):
                Dial.acc = {"K": (torch.zeros(len(sub), dtype=torch.float64, device=DEV), torch.zeros(len(sub), dtype=torch.float64, device=DEV))}; x = x0[off[i]:off[i + 1]][None].detach().requires_grad_(True); Dial.live = True
                with torch.enable_grad(), qlinear.device_context(DEV): y = ly(x, **net.kw(x))
                Dial.live = False; g2[off[i]:off[i + 1]] = torch.autograd.grad(y, x, g[off[i]:off[i + 1]][None])[0][0]; S[[ix[f"{net.P}layers.{L}.{s}"] for s in sub], i] = Dial.acc["K"][0].cpu().numpy(); del x, y
            done += [ix[f"{net.P}layers.{L}.{s}"] for s in sub]; g = g2; del ly, x0
        p = f"{W}/s{lo:02d}.npz"; np.savez(p + ".part.npz", i=np.array(done), S=S[done], g=np16(g)); os.replace(p + ".part.npz", p); torch.cuda.empty_cache(); print(f"layers {top - 1}..{lo} done, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True); top = lo
    z = np.load(f"{W}/kl.npz"); kl = np.bincount(z["posdoc"], z["klpos"].astype(float), N); p = a.out
    np.savez(p + ".part.npz", keys=np.array(keys), K=S, kl=kl, rows=np.bincount(z["posdoc"], minlength=N), tokens=np.diff(off), doc=np.array([str(d["doc"]) for d in docs]), Kmap=np.array([K[k] for k in keys]), **{k: z[k] for k in z.files}); os.replace(p + ".part.npz", p); shutil.rmtree(W)
    print(f"done {N} documents, {T} tokens, {time.time() - t0:.0f}s; half sum / KL {S.sum() / 2 / kl.sum():.3f}", flush=True)


main()
