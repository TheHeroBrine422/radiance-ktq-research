#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad316.py (w316) = w306's qad306.py with (a) several freed tensors (--free-key K1,K2: gate + up of one layer = the swj-coupled pair), (b) a dense-end
read (--eval-only with --free-key + --init: the student carries the freed tensors, state from a trainer checkpoint) and (c) --eval-sets NAME=GOLDEN[@DOCS.json],...
(several goldens in one student build; DOCS.json = a JSON list of document indices, the half to read; OUT/eval-NAME.json). The in-training judge reads of qad306 are
removed (the fresh pools are read only after the re-encode, by ev316.py). qad306's / qad298's header follows.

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


def install_free(a, stu, log, key):
    from safetensors import safe_open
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
    stu.free = getattr(stu, "free", []) + [fl]
    a.remap_lr = a.free_eff_lr                                   # Trainer: the ':m' group's peak lr (absolute weight lr; schedule = the scales')
    del old
    if stu.dev_of[li].type == "cuda":
        with torch.cuda.device(stu.dev_of[li]): torch.cuda.empty_cache()
    log(f"--free-key: {key} is dense (fp32 master {tuple(w0.shape)} from the original weight, std {float(w0.float().std()):.5f}); peak weight lr {a.free_eff_lr:g}, scales' lr {a.lr:g}")


_orig_build_student = Q.build_student


def build_student(a, dev, log, **kw):
    stu = _orig_build_student(a, dev, log, **kw)
    if getattr(a, "free_key", None) and (not getattr(a, "eval_only", None) or getattr(a, "init", None)):     # the dense-end read: freed tensors + --init CKPT/params.pt
        for key in a.free_key.split(","): install_free(a, stu, log, key)
    return stu


class Trainer(Q.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        fls = getattr(self.stu, "free", [])
        if fls:                                                  # the master weights are not log multipliers: no +-trust clamp
            ids = {id(fl.W) for fl in fls}
            self.scal = [p for p in self.scal if id(p) not in ids]
            self.log(f"free tensors {[fl.key for fl in fls]}: {sum(fl.W.numel() for fl in fls)} weights in the ':m' Adam group, lr x {self.a.free_eff_lr / self.a.lr:g} of the scales'")


@torch.no_grad()
def eval_sets(a, d, log):
    """w316 --eval-only with --eval-sets NAME=GOLDEN[@DOCS.json],..: qad220's eval_only loop (the trainer's own forward, segments of --Q tokens carrying the state)
    over each set's documents (DOCS.json: the document indices to read, kld.json order; default all) of one student build; OUT/eval-NAME.json per set
    {rows, kl_row, docs: [{i, tokens, rows, kl_sum}]}. --free-key + --init: the dense-end state (the freed tensors from a trainer checkpoint)."""
    assert d.world == 1 and not a.split_layers and a.tie_groups <= 1, "--eval-only: one card, no ties / split"
    dev = f"cuda:{d.local}"; torch.cuda.set_device(dev)
    stu = Q.build_student(a, dev, lambda s_: log(s_, True))
    Q.apply196(a, stu, log)
    Q.ATTN_GQA[0] = a.attn_gqa
    Q.apply_remap(a, stu, log)
    Q.use_seg_attention(stu)
    if a.compile_scales: Q.use_compiled_scales(stu, a.a8, a.a8_int8, a.dynamo_limit); log(f"QLinear scales compiled (a8 {a.a8}, int8 {a.a8_int8})")
    elif a.a8: Q.use_a8(stu, a.a8_int8)
    if a.init:
        z = torch.load(a.init, weights_only=False)["state"]
        extra = sorted(set(z) - set(stu.P)); assert not extra, f"--init {a.init}: {len(extra)} parameters this student does not have, e.g. {extra[:3]}"
        stu.load_state(z); log(f"state from {a.init}: {len(z)} parameters; the student has {len(stu.P)}")
    for spec in a.eval_sets.split(","):
        name, _, rest = spec.partition("="); gdir, _, dj = rest.partition("@")
        fn = os.path.join(a.out, f"eval-{name}.json")
        if os.path.exists(fn): log(f"{name}: {fn} exists, skipped"); continue
        gold = Q.D.Gold(gdir); idx = json.load(open(dj)) if dj else list(range(len(gold.docs)))
        docs = []; t0 = time.time(); kt = 0.0; nt = 0
        for k, i in enumerate(idx):
            n = gold.ntok(i)
            if len(gold.scored(i, 0, n)[0]) == 0: docs.append({"i": i, "tokens": n, "rows": 0, "kl_sum": 0.0}); continue
            big = n > 16384; stu.kvbuf = big; stu.kv_cap = n if big else 0
            prev, p, tot, rows = None, 0, 0.0, 0
            while p < n:
                q = min(n, p + a.Q); kl, m, prev = Q.seg_loss(stu, [gold], (0, i), p, q, prev); tot += float(kl); rows += m; p = q
            del prev; stu.kvbuf = False; stu.kv_cap = 0
            docs.append({"i": i, "tokens": n, "rows": rows, "kl_sum": tot}); kt += tot; nt += rows
            if k % 20 == 0 or k == len(idx) - 1: log(f"{name}: doc {k + 1} / {len(idx)}: running KL {kt / max(nt, 1):.6f} over {nt} rows, {time.time() - t0:.0f} s")
        rec = {"set": name, "golden": gdir, "docs_file": dj or None, "init": a.init, "free_key": a.free_key, "level": a.level, "a8": a.a8, "Q": a.Q,
               "rows": nt, "kl_row": kt / max(nt, 1), "wall_s": round(time.time() - t0, 1), "docs": docs}
        json.dump(rec, open(fn + ".part", "w")); os.replace(fn + ".part", fn)
        log(f"EVAL DONE {fn}: KL {rec['kl_row']:.6f} over {nt} gen rows, {len(docs)} documents, {rec['wall_s']} s")


_orig_parser = Q.parser
_orig_eval_only = Q.eval_only


def parser():
    ap = _orig_parser()
    ap.add_argument("--free-key", default=None, help="w298 / w316: the trunk linear(s) to free (comma list; dense, trained from the original weight)")
    ap.add_argument("--eval-sets", default=None, help="w316: with --eval-only: NAME=GOLDEN[@DOCS.json],... (one student build, OUT/eval-NAME.json per set)")
    ap.add_argument("--free-eff-lr", type=float, default=1e-4, help="w298: peak absolute weight lr of the freed tensor (Adam)")
    return ap


Q.build_student, Q.Trainer, Q.parser = build_student, Trainer, parser
Q.eval_only = lambda a, d, log: eval_sets(a, d, log) if a.eval_sets else _orig_eval_only(a, d, log)

if __name__ == "__main__":
    Q.main()
