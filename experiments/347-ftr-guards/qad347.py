#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad347.py (w347, INDEX #335) = qad345.py (host-offload FTR on qad220's two-card split loop, FV's trainer) plus one guard per flag, each off by default
(off = qad345 unchanged: the extra logging only reads values):

  --trust-ratio TAU   G2: after every Adam step of the freed tensors, a tensor whose step ||W_new - W_old|| exceeds TAU x ||W_old|| gets its step scaled down to
                      exactly TAU x ||W_old|| (fp32 host master; the Adam moments stay as updated); the card's bf16 copy is re-uploaded.
  --spike-rollback    G5 (needs --spike-skip X > 0): when the spike rule fires at step t (a corpus tag's TRAINING-BATCH KL > X x its EMA: no monitor / judge data),
                      the masters + Adam state are restored to before the last applied update (step t-1's: the update that produced the spiking forward) and
                      step t's gradient is dropped (qad343's skip). One level only: after a rollback the next applied step stores a new copy.
  --no-clip-doc       G6: segment gradients are never scaled (clip-doc's history and its would-clip count still run: train.jsonl `clip_doc` = would-clip events).
  --huber-row-cap C   G3: each scored row's loss rho(k) = k for k <= T, T (1 + ln(k / T)) above (gradient weight min(1, T / k)); T = C x the median of the last 500
                      training segments' median row KL (no cap before 32 segments). The returned / logged KL stays the true KL (value trick).
  --doc-weight P      G4: each training document's loss x w, w = (KL_doc + floor)^-P, KL_doc = the doc's mean scored-row KL of the step-0 model (V1.1 + the freed tensors
                      at their bf16 originals, FV's start), computed by a pre-pass over every document the plan trains (longest item of each doc; OUT/dockl.jsonl,
                      resumable), floor = --doc-weight-floor x the median doc KL, normalised to a row-weighted mean of 1 over the plan. Logged KL stays true.

  --measure-only      gradient-noise-scale measurement (McCandlish et al. 2018, B_simple = tr(Sigma) / |G|^2): NO update (the freed masters, card weights and Adam
                      state never change; clip-doc / clip-gnorm / spike skip do not act), per training segment (an 8k window or a short document) the freed tensors'
                      squared gradient norm per tensor of its per-row-mean gradient, per step the step's row-weighted mean gradient |G_step|^2 per tensor, and per
                      DOCUMENT (an item's windows summed over steps at the fixed weights, host fp32) |g_doc|^2 plus |G_group|^2 of consecutive completed documents
                      grouped to >= one step's mean gen rows -> OUT/meas347.jsonl (bnoise347.py makes the estimate). Use with --max-steps N, --spike-skip 0.
  --measure-from STATE  with --measure-only: the freed masters from a host-offload state.pt (snap.free_host.master, e.g. FV's step-40 state) instead of
                      the step-0 weights; the data starts at plan step 1 as usual (same data / order as the step-0 measurement).

Logs (all arms, values only): OUT/step347.jsonl (per step: each freed tensor's step ratio ||dW|| / ||W||, TAU caps, rollbacks), OUT/seg347.jsonl (per training
segment: step, golden, doc, tokens a..b, scored rows, true KL sum; G3 capped rows / T; G4 weight) -> which documents are behind a spike / rollback."""
import copy, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "345-critic2"))
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import qad345                     # noqa: E402  (patches qad343 -> qad326 -> qad323 -> qad220)
Q = qad345.Q
CUR = [None]                      # the trainer (seg_loss wrapper)
HUB = []                          # G3: recent training segments' median row KL (last 500)


def sqn(t):
    """fp64 squared norm of a host tensor in row chunks"""
    return sum(float((c.double() ** 2).sum()) for c in t.detach().split(512))


class Trainer(qad345.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        a = self.a; CUR[0] = self
        self.in_step = False; self.seg_buf = []; self.prev = None; self.n_rollback = 0; self.n_cap = 0; self.doc_w = {}
        on = a.trust_ratio > 0 or a.spike_rollback or a.no_clip_doc or a.huber_row_cap > 0 or a.doc_weight > 0 or a.measure_only
        if self.host is None:
            assert not on, "w347 guards: host-offload FTR only (--free-key + --free-offload host)"
            return
        Ps = [p for p in self.P if id(p) not in self.fids]
        assert not Ps or not (a.spike_rollback or a.no_clip_doc or a.trust_ratio > 0), f"w347 G2 / G5 / G6: freed tensors only ({len(Ps)} other trainables)"
        assert not a.spike_rollback or a.spike_skip > 0, "--spike-rollback needs --spike-skip X > 0"
        self._host_step = self.host.step; self.host.step = self.host_step
        if a.doc_weight > 0: self.doc_prepass()
        if a.measure_only: self.measure_setup()
        self.log(f"qad347: trust ratio {a.trust_ratio or 'off'}, spike rollback {a.spike_rollback}, clip-doc {'OFF' if a.no_clip_doc else 'on'}, "
                 f"huber row cap {a.huber_row_cap or 'off'}, doc weight {a.doc_weight or 'off'}; other trainables {len(Ps)}")

    def run_group(self, ss, lr):
        self.in_step = True; self.seg_buf = []
        try: return super().run_group(ss, lr)
        finally:
            self.in_step = False
            if self.d.rank == 0 and self.seg_buf:
                with open(os.path.join(self.a.out, "seg347.jsonl"), "a") as f:
                    for r in self.seg_buf: f.write(json.dumps(r) + "\n")

    def rec347(self, r):
        if self.d.rank == 0:
            with open(os.path.join(self.a.out, "step347.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")

    @torch.no_grad()
    def host_step(self, lr, f):
        """HostFreeCards.step + the step-ratio log, G2's cap and G5's pre-update copy"""
        H, a = self.host, self.a
        H.wait()
        before = [m.detach().clone() for m in H.m]
        opt0 = copy.deepcopy(H.opt.state_dict()) if a.spike_rollback else None
        self._host_step(lr, f)
        rec = {"step": int(getattr(self, "_step_no", 0)), "lr": lr, "ratio": [], "capped": []}
        for j, (p, m, b) in enumerate(zip(H.p, H.m, before)):
            d = m.detach() - b
            r = math.sqrt(sqn(d)) / max(math.sqrt(sqn(b)), 1e-30); rec["ratio"].append(r)
            if a.trust_ratio > 0 and r > a.trust_ratio:
                d.mul_(a.trust_ratio / r).add_(b); m.copy_(d)
                H.buf[0][j].copy_(m); p.copy_(H.buf[0][j], non_blocking=True)
                if p.device.type == "cuda": torch.cuda.current_stream(p.device).synchronize()
                rec["capped"].append([self.keys[j], r]); self.n_cap += 1
            del d
        if a.spike_rollback: self.prev = {"master": before, "opt": opt0, "step": rec["step"]}
        else: del before
        rec["n_cap"] = self.n_cap; self.rec347(rec)
        if rec["capped"]: self.log(f"G2 trust ratio {a.trust_ratio}: capped {rec['capped']} (caps so far {self.n_cap})")

    def spike_check(self, accs):
        skip = super().spike_check(accs)
        if skip and self.a.spike_rollback and self.host is not None:
            st = int(getattr(self, "_step_no", 0))
            if self.prev is not None:
                self.host.load(self.prev); self.n_rollback += 1
                self.rec347({"step": st, "rollback_to_before_step": self.prev["step"], "n_rollback": self.n_rollback})
                self.log(f"G5 ROLLBACK at step {st}: masters + Adam state restored to before step {self.prev['step']}'s update (rollbacks {self.n_rollback})")
                self.prev = None
            else:
                self.rec347({"step": st, "rollback": None, "why": "no applied update stored since the last rollback"}); self.log(f"G5: spike at step {st}, nothing to roll back")
        return skip

    def clip_seg_host(self, snap, m, N):
        if self.a.measure_only: self.measure_seg(m, N); return 1.0
        f = super().clip_seg_host(snap, m, N)
        return 1.0 if self.a.no_clip_doc else f

    # ---- gradient noise scale (--measure-only) ----
    @torch.no_grad()
    def measure_setup(self):
        a, H = self.a, self.host
        assert not (a.trust_ratio > 0 or a.spike_rollback or a.no_clip_doc or a.huber_row_cap > 0 or a.doc_weight > 0) and not a.spike_skip, \
            "--measure-only: no other guard, --spike-skip 0"
        assert not os.path.exists(os.path.join(a.out, "state.pt")), "--measure-only: fresh runs only (the document accumulators are not in state.pt)"
        if a.measure_from:
            z = torch.load(a.measure_from, weights_only=False, map_location="cpu", mmap=True)["snap"]["free_host"]["master"]
            for j, (p, m, v) in enumerate(zip(H.p, H.m, z)):
                assert m.shape == v.shape; m.copy_(v); H.buf[0][j].copy_(m); p.copy_(H.buf[0][j]); torch.cuda.current_stream(p.device).synchronize()
            self.log(f"measure: freed masters from {a.measure_from}")
        H.step = self.measure_step
        n = a.max_steps or len(self.steps)
        self.meas_target = float(np.mean([self.step_rows(s_) for s_ in range(min(n, len(self.steps)))]))
        self.meas_doc = {}; self.meas_grp = None; self.meas_seg = []
        self.meas_path = os.path.join(a.out, "meas347.jsonl")
        self.log(f"measure-only: no updates; document groups to >= {self.meas_target:.0f} gen rows (mean rows / step over {n} steps)")

    def meas_rec(self, r):
        with open(self.meas_path, "a") as f: f.write(json.dumps(r) + "\n")

    @torch.no_grad()
    def measure_seg(self, m, N):
        """one segment's freed-tensor gradient (p.grad = grad of its KL sum / N, bf16 on the cards): window record + host document accumulation"""
        H = self.host; rec = self.seg_buf[-1]; sc = N / m
        sq = [float(torch.linalg.vector_norm(p.grad, dtype=torch.float32)) ** 2 * sc * sc if p.grad is not None else 0.0 for p in H.p]
        it, n_doc = rec["it"], rec["n_doc"]
        self.meas_seg.append({"it": it, "a": rec["a"], "b": rec["b"], "rows": int(m), "sq": sq})
        d = self.meas_doc.get(it)
        if d is None: d = self.meas_doc[it] = {"v": [torch.zeros(p.shape, dtype=torch.float32) for p in H.p], "rows": 0, "segs": 0, "first_step": rec["step"], "a0": rec["a"]}
        for j, p in enumerate(H.p):
            if p.grad is not None: d["v"][j].add_(p.grad.detach().to("cpu", torch.bfloat16).float(), alpha=N)      # the KL-sum gradient of this window
        d["rows"] += int(m); d["segs"] += 1
        if rec["b"] < n_doc: return
        del self.meas_doc[it]
        g = self.meas_grp
        if g is None: g = self.meas_grp = {"v": [torch.zeros_like(v) for v in d["v"]], "rows": 0, "docs": []}
        dsq = [sqn(v) / d["rows"] ** 2 for v in d["v"]]
        for gv, v in zip(g["v"], d["v"]): gv.add_(v)
        g["rows"] += d["rows"]; g["docs"].append({"it": it, "g": rec["g"], "i": rec["i"], "rows": d["rows"], "windows": d["segs"], "steps": [d["first_step"], rec["step"]], "from": d["a0"], "sq": dsq})
        del d
        if g["rows"] >= self.meas_target:
            self.meas_rec({"kind": "group", "step": rec["step"], "rows": g["rows"], "docs": g["docs"], "G_sq": [sqn(v) / g["rows"] ** 2 for v in g["v"]]})
            self.meas_grp = None

    @torch.no_grad()
    def measure_step(self, lr, f):
        """replaces the host Adam step: |G_step|^2 per tensor from the accumulators (= the step's row-weighted mean gradient, no clip factor), no update"""
        H = self.host; H.wait()
        rows = sum(x["rows"] for x in self.meas_seg)
        self.meas_rec({"kind": "step", "step": int(getattr(self, "_step_no", 0)), "rows": rows, "segs": self.meas_seg, "G_sq": [sqn(a_) for a_ in H.acc],
                       "open_docs": len(self.meas_doc)})
        self.meas_seg = []
        for m, a_ in zip(H.m, H.acc): m.grad = None; a_.zero_()

    @torch.no_grad()
    def doc_prepass(self):
        """G4: KL_doc of every document the plan trains (its longest item), the step-0 model, segments of --Q carrying the state; OUT/dockl.jsonl (resumable)"""
        a, stu = self.a, self.stu
        its = sorted({it for st in self.steps for sid in st for (it, _, _) in sid})
        docs = {}
        for it in its:
            gi, i, n, nr = self.C.items[it][:4]; k = (os.path.realpath(self.C.g[gi].d), int(i))
            if k not in docs or n > docs[k][1]: docs[k] = (gi, n, nr)
        fn = os.path.join(a.out, "dockl.jsonl"); have = {}
        if os.path.exists(fn):
            for l in open(fn):
                if l.strip(): r = json.loads(l); have[(r["g"], r["i"])] = r
        t0 = time.time(); todo = [k for k in docs if k not in have]
        self.log(f"G4 pre-pass: {len(docs)} documents ({len(have)} done), step-0 model, segments of {a.Q}")
        for c_, k in enumerate(todo):
            gi, n, nr = docs[k]; g = self.C.g[gi]; stu.kv_cap = n + getattr(stu, "pos_off", 0)
            prev, p, tot, rows = None, 0, 0.0, 0
            with Q.devctx(stu.devs[-1]):
                while p < n:
                    q = min(n, p + a.Q); kl, m, prev = Q.seg_loss(stu, self.C.g, (gi, k[1]), p, q, prev); tot += float(kl); rows += m; p = q
            del prev; stu.kv_cap = 0
            for d_ in dict.fromkeys(str(x) for x in stu.devs):
                with torch.cuda.device(d_): torch.cuda.empty_cache()
            r = {"g": k[0], "i": k[1], "tokens": n, "rows": rows, "kl_sum": tot}; have[k] = r
            if self.d.rank == 0:
                with open(fn, "a") as f: f.write(json.dumps(r) + "\n")
            if c_ % 50 == 0: self.log(f"G4 pre-pass: {c_ + 1} / {len(todo)} docs, {time.time() - t0:.0f} s")
        kd = {k: r["kl_sum"] / r["rows"] for k, r in have.items() if k in docs and r["rows"] > 0}
        self.doc_w, floor, z = doc_weights(kd, {k: have[k]["rows"] for k in kd}, a.doc_weight, a.doc_weight_floor)
        ws = np.array(list(self.doc_w.values()))
        json.dump({"floor": floor, "median_doc_kl": floor / a.doc_weight_floor, "pow": a.doc_weight, "norm": z, "n": len(ws),
                   "w_min": float(ws.min()), "w_p10": float(np.quantile(ws, 0.1)), "w_med": float(np.median(ws)), "w_p90": float(np.quantile(ws, 0.9)), "w_max": float(ws.max())},
                  open(os.path.join(a.out, "docw.json"), "w"))
        self.log(f"G4 weights: floor {floor:.5f}, {len(ws)} docs, w min {ws.min():.3f} / median {np.median(ws):.3f} / max {ws.max():.3f}, {time.time() - t0:.0f} s")


def doc_weights(kd, rows, P, floor_frac):
    """G4: w = (KL_doc + floor)^-P, floor = floor_frac x median KL_doc, normalised so that sum(rows x w) = sum(rows); returns (weights, floor, norm)"""
    floor = floor_frac * float(np.median(list(kd.values())))
    w = {k: (v + floor) ** -P for k, v in kd.items()}
    z = sum(rows[k] * w[k] for k in w) / sum(rows[k] for k in w)
    return {k: v / z for k, v in w.items()}, floor, z


def huber_rho(v, T):
    """G3: rho(k) = k for k <= T, T (1 + ln(k / T)) above (C1; gradient weight min(1, T / k)); returns (rho, rows capped)"""
    if not math.isfinite(T): return v, 0
    big = v > T
    return torch.where(big, T * (1.0 + torch.log(v.clamp_min(T) / T)), v), int(big.sum())


def huber_seg(stu, g, it, a_, b_, prev, C):
    """qad220 seg_loss's KL with G3's per-row cap: (loss whose value is the true KL sum and whose gradient is rho's, rows, next state, info)"""
    gi, i = it; gold = g[gi]
    h, nxt = Q.run_segment(stu, gold.ids(i, a_, b_), a_, prev)
    j, r = gold.scored(i, a_, b_)
    if len(j) == 0: return torch.zeros((), device=h.device), 0, nxt, {}
    dev = h.device; ch = Q.KL_CHUNK[0]
    h = h[torch.from_numpy(j - a_).to(dev)]
    tid, tlp, ptail = Q.gold_targets(gold, r, dev)
    if stu.v2row is not None: tid = stu.v2row[tid]
    v = torch.cat([checkpoint(Q.chunk_kl_rows, h[c:c + ch], stu.head, tid[c:c + ch], tlp[c:c + ch], ptail[c:c + ch], use_reentrant=False) for c in range(0, len(j), ch)])
    kd = v.detach(); T = C * float(np.median(HUB)) if len(HUB) >= 32 else math.inf
    HUB.append(float(kd.median()))
    if len(HUB) > 500: del HUB[0]
    rho, ncap = huber_rho(v, T)
    tot = rho.sum(); true = kd.sum()
    return tot + (true - tot.detach()), len(j), nxt, {"T": T if math.isfinite(T) else None, "capped_rows": ncap}


_prev_seg_loss = Q.seg_loss


def seg_loss347(stu, g, it, a_, b_, prev, *args, **kw):
    """training segments (inside a step): G3 / G4 loss changes (logged value = the true KL) and the per-segment log; everything else -> the previous seg_loss"""
    T = CUR[0]
    if T is None or not T.in_step or args or kw: return _prev_seg_loss(stu, g, it, a_, b_, prev, *args, **kw)
    A = T.a; train = torch.is_grad_enabled(); info = {}
    if train and A.huber_row_cap > 0: kl, m, nxt, info = huber_seg(stu, g, it, a_, b_, prev, A.huber_row_cap)
    else: kl, m, nxt = _prev_seg_loss(stu, g, it, a_, b_, prev)
    if m and train and A.doc_weight > 0:
        w = T.doc_w.get((os.path.realpath(g[it[0]].d), int(it[1])), 1.0); info["w"] = w
        if w != 1.0: kl = kl * w + (kl - kl * w).detach()
    rec = {"step": int(getattr(T, "_step_no", 0)), "g": g[it[0]].name, "i": int(it[1]), "a": int(a_), "b": int(b_), "rows": int(m), "kl": float(kl) if m else 0.0, "grad": train}
    if A.measure_only:                                      # the plan item behind this segment (step index = _step_no - 1): its end -> the document's last window
        hit = [(sid, x) for sid, segs in enumerate(T.steps[rec["step"] - 1]) for x in segs if x[1] == a_ and x[2] == b_ and tuple(T.C.items[x[0]][:2]) == (it[0], it[1])]
        assert len(hit) == 1, (rec, hit)
        rec["sid"], rec["it"] = hit[0][0], int(hit[0][1][0]); rec["n_doc"] = int(T.C.items[rec["it"]][2])
    rec.update(info); T.seg_buf.append(rec)
    return kl, m, nxt


Q.seg_loss = seg_loss347
_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--trust-ratio", type=float, default=0.0, help="w347 G2: cap each freed tensor's step at TAU x ||W|| (0 = off)")
    ap.add_argument("--spike-rollback", action="store_true", help="w347 G5: on a spike skip, also undo the last applied update (masters + Adam state)")
    ap.add_argument("--no-clip-doc", action="store_true", help="w347 G6: never scale segment gradients (would-clip events still counted)")
    ap.add_argument("--huber-row-cap", type=float, default=0.0, help="w347 G3: per-row KL soft cap at C x the running median row KL (0 = off)")
    ap.add_argument("--doc-weight", type=float, default=0.0, help="w347 G4: per-document loss weight (KL_doc + floor)^-P from a step-0 pre-pass (0 = off)")
    ap.add_argument("--measure-only", action="store_true", help="w347: gradient-noise-scale measurement, no updates (OUT/meas347.jsonl)")
    ap.add_argument("--measure-from", default=None, help="w347: with --measure-only, the freed masters from this host-offload state.pt")
    ap.add_argument("--doc-weight-floor", type=float, default=0.25, help="w347 G4: floor = this x the median doc KL")
    return ap


Q.Trainer, Q.parser = Trainer, parser

if __name__ == "__main__":
    Q.main()
