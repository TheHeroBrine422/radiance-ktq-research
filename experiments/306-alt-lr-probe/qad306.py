#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad306.py (w306) = w298's qad298.py (copied) + judge reads DURING training. qad298's header follows.

qad298.py (w298) = tools/qad/qad220/qad220.py with ONE trunk tensor freed (the 27B transfer test of free-then-requant, #260).

Everything is qad220's (data plan, WSD schedule, a8-int8 / compiled forwards, frozen prefix, checkpoints, --eval-only); the only addition is
  --free-key KEY    the trunk linear KEY (e.g. model.language_model.layers.40.mlp.down_proj) is replaced by a dense bf16-forward linear whose fp32
                    master weight W starts at the ORIGINAL checkpoint weight (not the quantized one) and trains with Adam at the absolute weight lr
                    --free-eff-lr (peak, same WSD schedule as the scales); its own r / c scales are gone (folded into the later requant).
                    The master W sits in the trainer's parameter dict as 'KEY:m' (qad220's remap slot: own Adam group, not in the scales' +-trust
                    clamp after Trainer.__init__ below), so state.pt / ckpt-*/params.pt carry it.
Without --free-key this is qad220 unchanged (the scales-only control CTL).

Adam is scale-equivariant, so W with lr eff == the 0.8B recipe's W = W0 + sigma D with D lr eff / sigma (peak effective weight lr = D lr x sigma)."""
import json, os, sys, time, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "..", "tools", "qad", "qad220"), os.path.join(HERE, "..", "qad", "qad220"),
          os.path.join(HERE, "..", "..", "qad220")):                  # repo layout, deployed code/tools/qad/qad220 layout
    if os.path.exists(os.path.join(p, "qad220.py")): sys.path.insert(0, p); break
import torch
import torch.nn.functional as F
import qad220 as Q

BF = torch.bfloat16


class FreeLinear(torch.nn.Module):
    """dense trunk linear: y = x @ bf16(W)^T, W fp32 master (Parameter) initialised from the original weight"""
    def __init__(self, key, w0_bf16, dev):
        super().__init__()
        self.key = key
        self.W = torch.nn.Parameter(w0_bf16.to(dev).float())
        self.out_features, self.in_features = self.W.shape
        self.k, self.n = self.in_features, self.out_features
        self.r = self.c = None

    def forward(self, x):
        return F.linear(x, self.W.to(BF))


def install_free(a, stu, log):
    from safetensors import safe_open
    key = a.free_key
    assert key in stu.qlin, f"--free-key {key}: not a trunk linear of the student"
    n = key[len(stu.L) + 1:]; li = int(n.split(".")[0]); sub = n[len(str(li)) + 1:]
    ly = stu.layers[li]
    old = stu.qlin.pop(key)
    wn = key + ".weight"
    with safe_open(f"{stu.dir}/{stu.wmap[wn]}", "pt", device="cpu") as f: w0 = f.get_tensor(wn)
    assert tuple(w0.shape) == (old.n, old.k), (w0.shape, old.n, old.k)
    fl = FreeLinear(key, w0, stu.dev_of[li])
    parent = ly.get_submodule(sub.rsplit(".", 1)[0]); setattr(parent, sub.rsplit(".", 1)[1], fl)
    for s_ in ("r", "c"): stu.P.pop(f"{key}:{s_}", None)
    stu.P[key + ":m"] = fl.W
    stu.free = fl
    a.remap_lr = a.free_eff_lr                                   # Trainer: the ':m' group's peak lr (absolute weight lr; schedule = the scales')
    del old
    if stu.dev_of[li].type == "cuda":
        with torch.cuda.device(stu.dev_of[li]): torch.cuda.empty_cache()
    log(f"--free-key: {key} is dense (fp32 master {tuple(w0.shape)} from the original weight, std {float(w0.float().std()):.5f}); peak weight lr {a.free_eff_lr:g}, scales' lr {a.lr:g}")


_orig_build_student = Q.build_student


def build_student(a, dev, log, **kw):
    stu = _orig_build_student(a, dev, log, **kw)
    if getattr(a, "free_key", None) and not getattr(a, "eval_only", None): install_free(a, stu, log)
    return stu


class Trainer(Q.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        fl = getattr(self.stu, "free", None)
        if fl is not None:                                       # the master weight is not a log multiplier: no +-trust clamp
            self.scal = [p for p in self.scal if p is not fl.W]
            self.log(f"free tensor {fl.key}: {fl.W.numel()} weights in the ':m' Adam group, lr x {self.a.free_eff_lr / self.a.lr:g} of the scales'")
        self.jgold = None
        if self.a.judge_gold:
            self.jgold = Q.D.Gold(self.a.judge_gold)
            self.jfile = os.path.join(self.a.out, "judge.jsonl")
            self.jdone = set(json.loads(l)["thr"] for l in open(self.jfile)) if os.path.exists(self.jfile) else set()
            self.jtotal = float(self.a.rows if self.a.rows is not None else self.a.budgets.split(",")[-1])
            self.jcum = None
            self.log(f"judge reads: {self.a.judge_gold} ({len(self.jgold.docs)} docs), docs i % 2 == {self.a.judge_parity} every {self.a.judge_every:g} rows, all docs at 0 and at {self.jtotal:g}")

    @torch.no_grad()
    def judge_read(self, thr, rows, step):
        """w306: per-document KL sums (scored gen rows, segments of --Q tokens carrying the state = qad224's --eval-only loop) of the current state on the judge
        golden: the docs of one parity (the tuning half) at the intermediate reads, all docs at row 0 and at the end (the untuned half is read once, at the end)"""
        g, a, stu = self.jgold, self.a, self.stu
        full = thr == 0 or thr >= self.jtotal
        idx = [i for i in range(len(g.docs)) if full or i % 2 == a.judge_parity]
        t0 = time.time(); docs = []; kt = 0.0; nt = 0
        for i in idx:
            n = g.ntok(i)
            if len(g.scored(i, 0, n)[0]) == 0: docs.append([i, 0, 0.0]); continue
            big = n > 16384; stu.kvbuf = big; stu.kv_cap = n if big else 0
            prev, p, tot, nr = None, 0, 0.0, 0
            while p < n:
                q = min(n, p + a.Q); kl, m, prev = Q.seg_loss(stu, [g], (0, i), p, q, prev); tot += float(kl); nr += m; p = q
            del prev; stu.kvbuf = False; stu.kv_cap = 0
            docs.append([i, nr, tot]); kt += tot; nt += nr
        if stu.dev_of[0].type == "cuda": torch.cuda.empty_cache()
        rec = {"thr": thr, "rows": int(rows), "step": step, "full": bool(full), "kl_row": kt / max(nt, 1), "n_rows": nt, "wall_s": round(time.time() - t0, 1), "docs": docs}
        with open(self.jfile, "a") as f: f.write(json.dumps(rec) + "\n")
        self.jdone.add(thr)
        self.log(f"JUDGE read at {int(rows)} rows (step {step}): KL {rec['kl_row']:.6f} over {nt} rows, {len(idx)} docs, {rec['wall_s']} s")

    def run_group(self, ss, lr):
        if self.jgold is not None:
            if self.jcum is None: self.jcum = np.cumsum([self.step_rows(i) for i in range(len(self.steps))])
            if 0 not in self.jdone and ss[0] == 0: self.judge_read(0, 0, 0)
        out = super().run_group(ss, lr)
        if self.jgold is not None:
            rows = float(self.jcum[ss[-1]]); k = 0
            while k * self.a.judge_every <= rows + 1e-9:
                thr = k * self.a.judge_every
                if thr not in self.jdone and thr > 0: self.judge_read(thr, rows, ss[-1] + 1)
                k += 1
            if rows >= self.jtotal and self.jtotal not in self.jdone: self.judge_read(self.jtotal, rows, ss[-1] + 1)
        return out


_orig_parser = Q.parser


def parser():
    ap = _orig_parser()
    ap.add_argument("--free-key", default=None, help="w298: the trunk linear to free (dense, trained from its original weight)")
    ap.add_argument("--judge-gold", default=None, help="w306: judge golden dir read DURING training (per-document KL sums to OUT/judge.jsonl)")
    ap.add_argument("--judge-every", type=float, default=2.5e5, help="w306: rows between judge reads")
    ap.add_argument("--judge-parity", type=int, default=0, help="w306: intermediate reads cover the docs with i %% 2 == this (the tuning half); reads at row 0 and at the end cover all docs")
    ap.add_argument("--free-eff-lr", type=float, default=1e-4, help="w298: peak absolute weight lr of the freed tensor (Adam)")
    return ap


Q.build_student, Q.Trainer, Q.parser = build_student, Trainer, parser

if __name__ == "__main__":
    Q.main()
