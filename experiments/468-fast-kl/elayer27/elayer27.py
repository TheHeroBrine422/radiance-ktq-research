#!/usr/bin/env python3
"""elayer27.py DOCS.jsonl OUTDIR (box2, one card): layer-local error of w438's 17 levels of the 27B on the bf16 model's own layer inputs (PREREG.md; w459's definitions).  One layer on the card at a time; the bf16 stream is carried along, nothing big is stored.
Tensors with equal bytes are decoded once (dials share the root's); equal mixers run once.  OUTDIR/L<NN>.json per layer; the stream is saved when the time is up (exit 3)."""
import hashlib, json, os, sys, time
import numpy as np
import torch
from stream481 import BF, DEV, Net, np16, put, save, t16
from s481 import MIX, MLP, Stack, mixer
from ktquant_vjp import qlinear
OUT = sys.argv[2]; BUDGET = float(os.environ.get("BUDGET", 1250)); t0 = time.time(); os.makedirs(OUT, exist_ok=True)
A = "root root-s1 root-s2 p0122 p0205-s0 p0205-s1 root-nopsp root2-s0 root2-s1 dial-attn dial-gdn dial-gu dial-down onesided eactA eactC p0107".split()


class Acc:
    def __init__(s, H): s.d, s.du, s.dd = (torch.zeros(H, dtype=torch.float64, device=DEV) for _ in range(3)); s.doc = []
    def add(s, d, u): q = (d * d).sum(0).double(); s.d += d.sum(0).double(); s.du += (d * u).sum(0).double(); s.dd += q; s.doc.append(float(q.sum()))
    def final(s, N, Su, Suu):
        det = N * Suu - Su ** 2; ok = det > 1e-9 * (N * Suu).clamp(min=1e-30); b = torch.where(ok, (N * s.du - Su * s.d) / det.clamp(min=1e-30), torch.zeros_like(det)); mu = (s.d - b * Su) / N
        E, y = float(s.dd.sum()), float((mu ** 2 * N + 2 * mu * b * Su + b ** 2 * Suu).sum()); return {"E": E, "sys": y, "rand": E - y, "doc": s.doc}


@torch.no_grad()
def main():
    docs = [json.loads(l)["tokens"] for l in open(sys.argv[1])]; off = np.concatenate([[0], np.cumsum([len(d) for d in docs])]); net = Net("/data/q27/models/qwen38-27b-bf16"); S = {a: Stack({"stack": [f"/hero/q27/w438/lv/{a}/trunk"]}) for a in A}
    start = next((L for L in range(net.NL) if not os.path.exists(f"{OUT}/L{L:02d}.json")), net.NL)
    if start == net.NL: print("done before"); return
    if start: assert int(open(f"{OUT}/next").read()) == start; x = t16(np.load(f"{OUT}/x.npy")); print("resume at layer", start)
    else:
        from safetensors import safe_open
        k = f"{net.P}embed_tokens.weight"
        with safe_open(f"{net.d}/{net.wm[k]}", "pt") as f: x = f.get_slice(k)[:].to(BF)[torch.from_numpy(np.concatenate(docs).astype(np.int64))].to(DEV)
    for L in range(start, net.NL):
        if time.time() - t0 > BUDGET: print("time is up at layer", L); sys.exit(3)
        ly = net.layer(L); subs = MIX[net.types[L]] + MLP; bf = {s: ly.get_submodule(s) for s in subs}; dec, mods, mk, same = {}, {}, {}, {}
        for a in A:
            mods[a] = {}
            for s in subs:
                key = f"{net.P}layers.{L}.{s}"; r = S[a].raw(key); h = (s, hashlib.blake2b(b"".join(r[w].numpy().tobytes() for w in ("trellis", "suh", "svh"))).hexdigest())
                if h not in dec: q = qlinear.QLinear(key, r, S[a].codebook, S[a].table(), DEV); q.to(DEV); dec[h] = q
                mods[a][s] = dec[h]
            mk[a] = tuple(id(mods[a][s]) for s in MIX[net.types[L]]); same.setdefault(tuple(id(mods[a][s]) for s in subs), a)
        run = [a for a in A if same[tuple(id(mods[a][s]) for s in subs)] == a]; acc = {a: Acc(net.H) for a in run}; Su, Suu = (torch.zeros(net.H, dtype=torch.float64, device=DEV) for _ in range(2)); y = torch.empty_like(x); N, neq = 0, 0; du = []
        for i in range(len(docs)):
            q = x[off[i]:off[i + 1]][None]
            with qlinear.device_context(DEV):
                kw = net.kw(q); put(ly, bf); mid = q + mixer(ly, net.ad, q, kw); o = (mid + ly.mlp(ly.post_attention_layernorm(mid)))[0]; y[off[i]:off[i + 1]] = o
                if i == 0: neq = int((ly(q, **net.kw(q))[0] != o).any(1).sum())
                ref = o.float(); u = (ref - q[0].float())[1:]; Su += u.sum(0).double(); z = (u * u).sum(0).double(); Suu += z; du.append(float(z.sum())); N += len(u); M = {}
                for a in run:
                    put(ly, mods[a])
                    if mk[a] not in M: M[mk[a]] = q + mixer(ly, net.ad, q, kw)
                    c = M[mk[a]]; acc[a].add(((c + ly.mlp(ly.post_attention_layernorm(c)))[0].float() - ref)[1:], u)
        put(ly, bf); R = {a: acc[a].final(N, Su, Suu) for a in run}; json.dump({"U": float(Suu.sum()), "docU": du, "rows": N, "decomposed_neq_rows_doc0": neq, "levels": {a: R[same[tuple(id(mods[a][s]) for s in subs)]] for a in A}, "distinct": len(run), "sec": time.time() - t0}, open(f"{OUT}/L{L:02d}.part", "w"))
        x = y; save(f"{OUT}/x.npy", np16(x)); open(f"{OUT}/next", "w").write(str(L + 1)); os.replace(f"{OUT}/L{L:02d}.part", f"{OUT}/L{L:02d}.json"); del ly, dec, mods, acc, bf; torch.cuda.empty_cache()
        if L % 4 == 3 or L < 2: print(f"layer {L}: {len(run)} different levels, {neq} rows differ between the two bf16 paths, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    os.remove(f"{OUT}/x.npy"); print(f"done {time.time() - t0:.0f}s")


main()
