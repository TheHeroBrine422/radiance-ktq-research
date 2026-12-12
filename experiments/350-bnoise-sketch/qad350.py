#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad350.py (w350, INDEX #338) = qad347.py --measure-only with per-DOCUMENT gradient sketches instead of w347's two-batch groups.

w347's estimator only had per-batch norms (|G|^2 came out negative in ~75 % of the ~10-document batches). Here every finished document d (a plan item: its
windows summed over steps at the fixed weights, host fp32, the KL-SUM gradient g_d = sum over its windows of d(KL sum)/dW, gen rows n_d) is stored as
  - the exact |g_d|^2 per freed tensor (fp64), and
  - a block count-sketch s_d per tensor: fixed seeded +-1 signs (seed --sketch-seed + tensor index), the flattened tensor x signs reshaped to (-1, m) and summed
    over rows -> R^m (fp64 accumulation, stored fp32). E_signs <s_a, s_b> = <g_a, g_b> (unbiased; error ~ |g_a||g_b| / sqrt(m) per pair).
  -> OUT/sk350.f32 (append: 4 x m fp32 per document, tensor order of the freed keys) + OUT/sk350.jsonl (one line per document, written after its sketch: it, g, i,
     rows, windows, steps, exact sq, sketch sq, and on every 5th document the in-run sketch check vs the previous one: exact <g_d, g_prev> and the sketch's).
bnoise350.py builds the N x N Gram matrices and the full-sample estimates (|G|^2 from all distinct-document pairs, bootstrap over documents).
The per-window / per-step records of qad347 (OUT/meas347.jsonl `step` records) stay; w347's `group` records are not written.
Flags: --sketch-m M (default 131072; must divide every freed tensor's size), --sketch-seed S. Use with --measure-only (fresh runs; no resume)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "347-ftr-guards"))
import numpy as np
import torch
import qad347                     # noqa: E402  (patches qad345 -> qad343 -> ... -> qad220)
Q = qad347.Q
CHUNK = 1 << 22                   # elements per host chunk (16 MB fp32)
CHECK_EVERY = 5                   # the in-run sketch check (exact <g_d, g_prev>, ~1 s of host time a document) on every 5th document


def make_signs(n, seed):
    """n fixed Rademacher signs (int8 +-1) from a seeded CPU generator"""
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, 2, (n,), generator=g, dtype=torch.int8).mul_(2).sub_(1)


@torch.no_grad()
def sketch(v, sign, m):
    """block count-sketch of host tensor v: s[k] = sum_r sign[r m + k] v[r m + k] over the flattened tensor (fp64 accumulation) -> fp32 [m]"""
    f = v.reshape(-1); s = sign.reshape(-1); n = f.numel()
    assert s.numel() == n and n % m == 0, (n, s.numel(), m)
    step = max(m, CHUNK // m * m); out = torch.zeros(m, dtype=torch.float64)
    for c in range(0, n, step):
        out += (f[c:c + step].view(-1, m) * s[c:c + step].view(-1, m)).sum(0, dtype=torch.float64)
    return out.float()


@torch.no_grad()
def dot(a, b):
    """<a, b> of two same-shape fp32 host tensors: fp32 dot per 4M-element chunk, fp64 sum over chunks"""
    fa, fb = a.reshape(-1), b.reshape(-1)
    return sum(float(torch.dot(fa[c:c + CHUNK], fb[c:c + CHUNK])) for c in range(0, fa.numel(), CHUNK))


class Trainer(qad347.Trainer):
    @torch.no_grad()
    def measure_setup(self):
        super().measure_setup()
        a, H = self.a, self.host; m = a.sketch_m; t0 = time.time()
        for p in H.p: assert p.numel() % m == 0, f"--sketch-m {m} does not divide {tuple(p.shape)}"
        self.sk_sign = [make_signs(p.numel(), a.sketch_seed + j) for j, p in enumerate(H.p)]
        self.sk_prev = None; self.sk_n = 0; self.sk_t = 0.0
        self.sk_bin = os.path.join(a.out, "sk350.f32"); self.sk_meta = os.path.join(a.out, "sk350.jsonl")
        assert not os.path.exists(self.sk_meta) and not os.path.exists(self.sk_bin), "qad350: fresh runs only (sk350.* exist)"
        json.dump({"m": m, "seed": a.sketch_seed, "keys": list(self.keys), "shapes": [list(p.shape) for p in H.p], "dtype": "float32",
                   "layout": "per document: len(keys) x m fp32, keys order", "gradient": "KL-sum gradient of the document (windows summed, bf16 window grads)"},
                  open(os.path.join(a.out, "sk350-info.json"), "w"), indent=1)
        self.log(f"qad350: block count-sketch m {m}, seed {a.sketch_seed}, {len(H.p)} tensors ({sum(p.numel() for p in H.p) / 1e6:.1f} M values), "
                 f"signs in {time.time() - t0:.1f} s -> {self.sk_bin}")

    @torch.no_grad()
    def measure_seg(self, m, N):
        """qad347.measure_seg's window record + document accumulation; a finished document -> exact |g_d|^2 + sketch (+ the check vs the previous one)"""
        H = self.host; rec = self.seg_buf[-1]; sc = N / m
        sq = [float(torch.linalg.vector_norm(p.grad, dtype=torch.float32)) ** 2 * sc * sc if p.grad is not None else 0.0 for p in H.p]
        it, n_doc = rec["it"], rec["n_doc"]
        self.meas_seg.append({"it": it, "a": rec["a"], "b": rec["b"], "rows": int(m), "sq": sq})
        d = self.meas_doc.get(it)
        if d is None: d = self.meas_doc[it] = {"v": [torch.zeros(p.shape, dtype=torch.float32) for p in H.p], "rows": 0, "segs": 0, "first_step": rec["step"], "a0": rec["a"]}
        for j, p in enumerate(H.p):
            if p.grad is not None: d["v"][j].add_(p.grad.detach().to("cpu", torch.bfloat16).float(), alpha=N)      # this window's KL-sum gradient
        d["rows"] += int(m); d["segs"] += 1
        if rec["b"] < n_doc: return
        del self.meas_doc[it]
        t0 = time.time(); M = self.a.sketch_m
        sk = [sketch(v, s, M) for v, s in zip(d["v"], self.sk_sign)]
        r = {"n": self.sk_n, "it": it, "g": rec["g"], "i": rec["i"], "rows": d["rows"], "windows": d["segs"], "steps": [d["first_step"], rec["step"]],
             "from": d["a0"], "sq": [dot(v, v) for v in d["v"]], "sk_sq": [float(x.double().pow(2).sum()) for x in sk]}
        if self.sk_prev is not None and self.sk_n % CHECK_EVERY == 0:
            pv, ps, pn = self.sk_prev
            r["chk"] = {"prev_n": pn, "dot": [dot(v, w) for v, w in zip(d["v"], pv)], "sk_dot": [float((x.double() * y.double()).sum()) for x, y in zip(sk, ps)]}
        with open(self.sk_bin, "ab") as f: f.write(torch.cat(sk).numpy().tobytes())
        with open(self.sk_meta, "a") as f: f.write(json.dumps(r) + "\n")
        self.sk_prev = (d["v"], sk, self.sk_n) if (self.sk_n + 1) % CHECK_EVERY == 0 else None; self.sk_n += 1; self.sk_t += time.time() - t0
        if self.sk_n % 100 == 0: self.log(f"qad350: {self.sk_n} documents sketched, {self.sk_t:.0f} s host time so far, open documents {len(self.meas_doc)}")


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--sketch-m", type=int, default=131072, help="w350: sketch width per freed tensor (must divide each tensor's size)")
    ap.add_argument("--sketch-seed", type=int, default=350, help="w350: sign seed (tensor j uses seed + j)")
    return ap


Q.Trainer, Q.parser = Trainer, parser

if __name__ == "__main__":
    Q.main()
