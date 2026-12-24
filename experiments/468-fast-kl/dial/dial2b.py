#!/usr/bin/env python3
"""dial2b.py OUT.npz --docs text.jsonl,tools.jsonl,agentic.jsonl [--check] (box2, one card): the per-tensor error dial of a uniform 2B level.

Every trunk linear i answers y_i(t_i) = W_i x + t_i (W_q,i - W_i) x at t_i = 1.   s_i = d KL / d t_i = sum over ALL positions of g_i . (y_q,i - W_i x),  g_i = d(sum over SCORED rows of the exact KL(bf16 || student)) / d y_i.
The loss counts scored rows only (gen mask: what the model writes itself); an unscored position enters only through what it does to later scored rows.  If KL is quadratic in the errors, sum_i s_i = 2 KL.
One forward and two backward passes per document (exact KL; one draw of sampled labels), whole document from position 0, no store: each linear is wrapped, its output error is formed in the forward and kept (bf16) until the backward.
OUT: keys, K[tensor, doc] = s_i;  F[tensor, doc] = the same product with the sampled-label gradient (0.5 * F_i^2 summed over documents = the second-order price, F_i F_j its cross terms);  Fpos[tensor, doc] = sum_t (g . e)_t^2;  kl, rows, tokens, part, category, doc.  Restartable: a checkpoint every 25 documents.
--check: finite differences of the real KL in t for six tensors on two documents."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import qlinear  # noqa: E402
from ktquant_vjp.model import Model  # noqa: E402
from store481 import forward  # noqa: E402
MODEL, BF = "/data/w436/model", torch.bfloat16


class Dial(torch.nn.Module):
    col, acc, live, host = None, None, False, False                                         # which backward runs, where its sums go
    def __init__(self, q, w, i): super().__init__(); self.q, self.w, self.i, self.t = q, w, i, 1.0; self.in_features, self.out_features = q.k, q.n
    def forward(self, x):
        y = self.q(x)
        if self.t != 1.0: y = (y.float() + (self.t - 1) * (y.float() - (x @ self.w.T).float())).to(BF)
        if Dial.live and y.requires_grad:                                      # the graph's own forward; the checkpoint's recompute (live = False) builds tensors no backward passes through
            i, e = self.i, (y.detach().float() - (x.detach() @ self.w.T).float()).to(BF)
            if Dial.host: e = e.cpu()
            def hook(g): s = (g.float() * e.to(g.device).float()).sum(-1); Dial.acc[Dial.col][0][i] += s.sum().double(); Dial.acc[Dial.col][1][i] += (s * s).sum().double()
            y.register_hook(hook)
        return y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--docs", required=True); ap.add_argument("--level", default="/hero/q27/w480/levels/K2.5"); ap.add_argument("--limit", type=int); ap.add_argument("--check", action="store_true"); ap.add_argument("--probe", action="store_true", help="only the longest document: memory, open files; nothing saved"); ap.add_argument("--offload", action="store_true", help="documents above 4,096 tokens keep the output errors on the host"); ap.add_argument("--budget", type=float, default=1300); ap.add_argument("--seed", type=int, default=481)
    a = ap.parse_args(); dev = torch.device("cuda:0"); t0 = time.time(); docs = []
    for f in a.docs.split(","): docs += [json.loads(l) for l in list(open(f))[:a.limit]]
    P = Model(MODEL, [dev], level_dir=a.level, shift_conv=True, log=lambda *x: None); R = Model(MODEL, [dev], shift_conv=True, log=lambda *x: None); keys = sorted(P.qlin); assert len(keys) == 150, len(keys); D = {}
    for i, k in enumerate(keys):
        L, sub = k.split("layers.")[1].split(".", 1); assert k.startswith("model.language_model.layers."), k; ref = R.layers[int(L)].get_submodule(sub); assert ref.bias is None and ref.weight.dtype == BF
        D[k] = Dial(P.qlin[k], ref.weight, i); p, n = sub.rsplit(".", 1); setattr(P.layers[int(L)].get_submodule(p), n, D[k])
    N, T = len(docs), len(keys); O = {"K": np.zeros((T, N)), "F": np.zeros((T, N)), "Fpos": np.zeros((T, N)), "kl": np.zeros(N), "rows": np.zeros(N, np.int64)}; start = 0; ck = a.out + ".ck.npz"
    if os.path.exists(ck) and not a.check: z = np.load(ck); start = int(z["next"]); [O[k].__setitem__(..., z[k]) for k in O]; print("resume at document", start)

    def rows_of(d): g = np.asarray(d["gen"], bool); return torch.from_numpy(np.nonzero(g[1:])[0]).to(dev)
    @torch.no_grad()
    def kl_of(d):
        ids = np.asarray(d["tokens"], np.int64); j = rows_of(d); _, h = forward(P, ids, False); _, r = forward(R, ids, False); v = 0.0
        for c in range(0, len(j), 192): lp, lr = (torch.log_softmax(M.logits(q[j[c:c + 192]]), -1).double() for M, q in ((P, h), (R, r))); v += float((lr.exp() * (lr - lp)).sum())
        return v
    def one(d, G):
        ids = np.asarray(d["tokens"], np.int64); j = rows_of(d); Dial.acc = {c: (torch.zeros(T, dtype=torch.float64, device=dev), torch.zeros(T, dtype=torch.float64, device=dev)) for c in "KF"}
        Dial.live, Dial.host = True, a.offload and len(ids) > 4096
        with torch.enable_grad(): B, h = forward(P, ids, True)
        Dial.live = False
        with torch.no_grad(): _, hr = forward(R, ids, False)
        hs = h[j]; S = {c: torch.zeros_like(hs) for c in "KF"}; kl = 0.0
        for c in range(0, len(j), 192):
            leaf = hs[c:c + 192].detach().requires_grad_(True); lp = torch.log_softmax(P.logits(leaf), -1); y = torch.multinomial(lp.detach().exp(), 1, generator=G); S["F"][c:c + 192] = torch.autograd.grad(-lp.gather(1, y).sum(), leaf, retain_graph=True)[0]
            with torch.no_grad(): lr = torch.log_softmax(R.logits(hr[j[c:c + 192]]), -1)
            q = (lr.exp() * (lr - lp)).sum(); S["K"][c:c + 192] = torch.autograd.grad(q, leaf)[0]; kl += float(q.detach())
        for c in "KF": Dial.col = c; torch.autograd.grad(hs, B[0], grad_outputs=S[c], retain_graph=c == "K")
        return kl, len(j)

    G = torch.Generator(device=dev).manual_seed(a.seed); nfd = lambda: len(os.listdir("/proc/self/fd"))
    if a.probe:
        d = max(docs, key=lambda d: len(d["tokens"])); print(f"open files with both models loaded {nfd()}, allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB"); k, r = one(d, G)
        print(f"PROBE OK: {len(d['tokens'])} tokens, {r} scored rows, KL a row {k / r:.4f}, peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB, open files {nfd()}, {time.time() - t0:.0f}s"); return
    if a.check:
        two = sorted(docs, key=lambda d: abs(len(d["tokens"]) - 900))[:2]; s = np.zeros(T); k0 = 0
        for d in two: k, _ = one(d, G); k0 += k; s += Dial.acc["K"][0].cpu().numpy()
        print(f"KL {k0:.4f} from the pass, {sum(kl_of(d) for d in two):.4f} read; sum of s_i / 2 KL = {s.sum() / 2 / k0:.3f}")
        for k in [keys[i] for i in np.argsort(-abs(s))[[0, 3, 10, 30, 60, 100]]]:
            v = []
            for t in (.8, 1.2): D[k].t = t; v.append(sum(kl_of(d) for d in two))
            D[k].t = 1.0; print(f"{k.split('language_model.')[1]}: s {s[D[k].i]:+.4f}, finite difference {(v[1] - v[0]) / .4:+.4f}")
        for q in D.values(): q.t = .8
        lo = sum(kl_of(d) for d in two)
        for q in D.values(): q.t = 1.2
        print(f"all tensors together: sum s {s.sum():+.4f}, finite difference {(sum(kl_of(d) for d in two) - lo) / .4:+.4f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"); return
    def dump(p, **x): np.savez(p + ".part.npz", **O, **x); os.replace(p + ".part.npz", p)
    for n in range(start, N):
        if time.time() - t0 > a.budget: dump(ck, next=n); print("budget used at document", n); sys.exit(3)
        G.manual_seed(a.seed * 100003 + n); O["kl"][n], O["rows"][n] = one(docs[n], G); O["K"][:, n], O["F"][:, n], O["Fpos"][:, n] = Dial.acc["K"][0].cpu().numpy(), Dial.acc["F"][0].cpu().numpy(), Dial.acc["F"][1].cpu().numpy()
        if n % 25 == 24: dump(ck, next=n + 1); print(f"doc {n + 1}/{N} {time.time() - t0:.0f}s, sum s / 2 KL so far {O['K'].sum() / 2 / O['kl'].sum():.3f}", flush=True)
    dump(a.out, keys=np.array(keys), tokens=np.array([len(d["tokens"]) for d in docs]), part=np.array([d["part"] for d in docs]), category=np.array([d["category"] for d in docs]), doc=np.array([d["doc"] for d in docs])); print(f"done {N} documents {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__": main()
