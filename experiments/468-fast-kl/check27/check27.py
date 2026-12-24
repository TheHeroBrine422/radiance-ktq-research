#!/usr/bin/env python3
"""check27.py OUT.npz (box2, one card): real KL of several frozen-code changes of the 27B on the gradient documents of part P1, in the arithmetic of stream481.py; all streams in one sweep, one layer on the card.  Restartable: streams are saved when the time is up (exit 3)."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from stream481 import BF, DEV, Net, np16, put, quant, save, t16
from s481 import MIX, MLP, Stack
from ktquant_vjp import qlinear
M = "/data/q27/models/qwen38-27b-bf16"; OUT = sys.argv[1]; W = OUT + ".ck"; BUDGET = float(os.environ.get("BUDGET", 1250)); t0 = time.time()


class Step(Stack):
    """the point's codes with scales moved by t from the point's to another level's (linear, f32)"""
    def __init__(self, pt, sp, t): super().__init__(pt); self.b, self.t = Stack(sp), t
    def raw(self, k): r, q = super().raw(k), self.b.raw(k); return dict(r, **{w: r[w].float() + self.t * (q[w].float() - r[w].float()) for w in ("suh", "svh")})


@torch.no_grad()
def main():
    pt = json.load(open("spec/point27.json")); sp = {s["name"]: s for s in json.load(open("spec/w27.json"))}; L_ = {"root": Stack(pt), "r13g05": Stack(sp["r13g05"]), "r0064": Stack(sp["r0064"]), "r13g05+1/4": Step(pt, sp["r13g05"], .25), "r13g05-1/4": Step(pt, sp["r13g05"], -.25)}
    docs = [json.loads(l) for l in open("g27b/P1.jsonl")]; lens = [len(d["tokens"]) for d in docs]; off = np.concatenate([[0], np.cumsum(lens)]); net = Net(M); names = ["bf16", *L_]; start = 0
    if os.path.exists(f"{W}/next"): start = int(open(f"{W}/next").read()); X = {n: t16(np.load(f"{W}/{i}.npy")) for i, n in enumerate(names)}; print("resume at layer", start)
    else:
        from safetensors import safe_open
        k = f"{net.P}embed_tokens.weight"
        with safe_open(f"{net.d}/{net.wm[k]}", "pt") as f: e = f.get_slice(k)[:].to(BF)[torch.from_numpy(np.concatenate([d["tokens"] for d in docs]).astype(np.int64))].to(DEV)
        X = {n: e for n in names}
    for L in range(start, net.NL):
        if time.time() - t0 > BUDGET:
            os.makedirs(W, exist_ok=True); [save(f"{W}/{i}.npy", np16(X[n])) for i, n in enumerate(names)]; open(f"{W}/next", "w").write(str(L)); print("time is up at layer", L); sys.exit(3)
        ly = net.layer(L); subs = MIX[net.types[L]] + MLP; bf = {s: ly.get_submodule(s) for s in subs}; cache = {}
        for n in names:
            put(ly, bf if n == "bf16" else quant(net, ly, L, L_[n], cache)); y = torch.empty_like(X[n])
            with qlinear.device_context(DEV):
                for i in range(len(docs)): s, e = off[i], off[i + 1]; q = X[n][s:e][None]; y[s:e] = ly(q, **net.kw(q))[0]
            X[n] = y
        put(ly, bf); del ly, cache, bf
        if L % 8 == 7: print(f"layer {L} {time.time() - t0:.0f}s", flush=True)
    norm, head = net.tail(); kl = np.zeros((len(L_), len(docs))); rows = np.zeros(len(docs), np.int64)
    for i, d in enumerate(docs):
        j = torch.from_numpy(np.nonzero(np.asarray(d["gen"], bool)[1:])[0]).to(DEV) + int(off[i]); rows[i] = len(j)
        for c in range(0, len(j), 128):
            lr = torch.log_softmax(F.linear(norm(X["bf16"][j[c:c + 128]]), head).float(), -1); p = lr.exp()
            for a, n in enumerate(L_): kl[a, i] += float((p * (lr - torch.log_softmax(F.linear(norm(X[n][j[c:c + 128]]), head).float(), -1))).sum(1).double().sum())
    np.savez(OUT, names=np.array(list(L_)), kl=kl, rows=rows, doc=np.array([d["doc"] for d in docs]), category=np.array([d["category"] for d in docs])); print(f"done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


main()
