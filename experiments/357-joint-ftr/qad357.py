#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad357.py (w357, INDEX #345) = qad351.py (host-offload FTR + chat monitor / abort) made JOINT: the freed tensors' weights and every trunk scale vector train
together (w356's plan). All flags off = qad351 unchanged.

  --scales-lr X            the scale vectors' own lr schedule (the V1.1 heal's): peak X, warmup --scales-warmup optimizer steps (default 8), constant, linear decay
                           to 0 over the last --scales-decay-frac (default 0.2) of the budget's rows = qad220.group_lr with the decay start computed as
                           qad220.decay_start_step at that fraction. The freed weights keep the main schedule (--lr / --free-eff-lr, --warmup-frac,
                           --decay-shape). Applied right before the scales' Adam step (the scale groups' lr = schedule x base / --lr). Logged per step to
                           OUT/lr357.jsonl (step, lr_w, lr_s). Without the flag the scales follow the main schedule (qad220's behaviour).
  --clip-doc-scope weights per-document clipping (qad220 clip-doc C) measured and applied on the freed tensors' segment gradient only; the scales' segment
                           gradients are never scaled (default `all` = qad326's rule over scales + weights). The host-offload loop flushes the weights' segment
                           gradient with the factor, so weights-only clipping costs nothing extra.
  --measure-only (+ qad347's flags) with trainable scales: B_noise of scales, weights and both (w357 §1). NO update of anything (the scales' Adam step is a
                           no-op, the host step is qad347's measure_step). Per finished document d (its windows summed over steps, at the fixed start weights):
                             weights: qad350's block count-sketch of g_d per freed tensor (m = --sketch-m) in the raw metric and in the Adam metric
                                      (g_d / (sqrt(v_hat) + eps), v_hat from --bn-adam-from), plus both exact |g_d|^2 per tensor;
                             scales:  the EXACT KL-sum gradient of all trainable scale vectors (fp32, opt order) -> OUT/bn357-s.f32 (one row per document);
                                      the Adam metric's 1 / (sqrt(v_hat) + eps) once -> OUT/bn357-s-inv.f32.
                           -> OUT/bn357-w.f32 (per document: raw sketches [T, m] then Adam sketches [T, m]), OUT/bn357.jsonl (meta, exact squares, the in-run
                           sketch check every 5th document), OUT/bn357-info.json. bnoise357.py makes the estimates. Use with --clip-gnorm 0, --spike-skip 0.
  --bn-adam-from STATE     a joint state.pt (the W357 warm-up) whose Adam second moments define the Adam metric (bias-corrected, the run's beta2 / eps).

qad351's monitors (fixed eval, --monitor-chat with its abort rule, --monitor2 report only) are unchanged."""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "351-batch-queue"))
sys.path.insert(0, os.path.join(HERE, "..", "350-bnoise-sketch"))
import numpy as np
import torch
import qad351                     # noqa: E402  (patches qad349 -> qad347 -> qad345 -> qad343 -> qad326 -> qad323 -> qad220)
import qad350                     # noqa: E402  (its Trainer / parser patch is overridden below; only its sketch helpers and --sketch-m / --sketch-seed are used)
Q = qad351.Q
qad349 = qad351.qad349
CHUNK = qad350.CHUNK
SCH = {}                          # make_lr's arguments (cum, last, k0, N): the scales' schedule needs them


_make_lr = Q.make_lr


def make_lr(a, cum, last, fork_last, k0, N):
    SCH.update(cum=cum, last=last, k0=k0, N=N)
    return _make_lr(a, cum, last, fork_last, k0, N)


Q.make_lr = make_lr


def budget_of(a):
    return float(a.rows) if getattr(a, "rows", None) else float(a.budgets.split(",")[-1])


def scales_lr_fn(a):
    """the scales' lr of the optimizer step that starts at plan step s (qad220's WSD: warmup, constant, linear decay over the last --scales-decay-frac rows)"""
    cum, last, k0, N = SCH["cum"], SCH["last"], SCH["k0"], SCH["N"]
    fork_sc = int(np.searchsorted(cum, (1 - a.scales_decay_frac) * budget_of(a), side="left")) + 1
    return (lambda s: Q.group_lr(s, k0, last, fork_sc, a.scales_lr, a.scales_warmup, N)), fork_sc


@torch.no_grad()
def scaled_sketch(v, inv, sign, m):
    """qad350.sketch of v * inv (elementwise, chunked: no full-size temporary)"""
    f, w, s = v.reshape(-1), inv.reshape(-1), sign.reshape(-1); n = f.numel()
    assert w.numel() == n and s.numel() == n and n % m == 0
    step = max(m, CHUNK // m * m); out = torch.zeros(m, dtype=torch.float64)
    for c in range(0, n, step):
        out += (f[c:c + step].view(-1, m) * w[c:c + step].view(-1, m) * s[c:c + step].view(-1, m)).sum(0, dtype=torch.float64)
    return out.float()


@torch.no_grad()
def scaled_sq(v, inv):
    """|v * inv|^2 (fp64 over fp32 chunks)"""
    f, w = v.reshape(-1), inv.reshape(-1)
    return sum(float((f[c:c + CHUNK] * w[c:c + CHUNK]).double().pow(2).sum()) for c in range(0, f.numel(), CHUNK))


def adam_inv(st, beta2, eps):
    """1 / (sqrt(v / (1 - beta2^t)) + eps) of one Adam state entry (fp32, host)"""
    t = float(st["step"]); v = st["exp_avg_sq"].float().cpu()
    return 1.0 / ((v / (1.0 - beta2 ** t)).sqrt() + eps)


class Trainer(qad351.Trainer):
    def __init__(self, *args, **kw):
        a = args[0]
        if a.measure_only and a.scales_lr: raise SystemExit("qad357: --measure-only takes no --scales-lr (nothing is updated)")
        super().__init__(*args, **kw)
        self.lr_s = None; self.lr_w = None; self.slr = None
        if self.a.scales_lr:
            self.slr, fork_sc = scales_lr_fn(self.a)
            self._opt_step = self.opt.step; self.opt.step = self.scales_step
            self.log(f"qad357: scales' own schedule: peak {self.a.scales_lr:g}, warmup {self.a.scales_warmup} steps, linear decay from plan step {fork_sc} "
                     f"(last {self.a.scales_decay_frac:g} of {budget_of(self.a):.0f} rows) to step {SCH['last']}; freed weights on the main schedule "
                     f"(peak {self.a.free_eff_lr:g}, warmup {self.a.warmup}, {self.a.decay_shape})")
        if self.a.clip_doc_scope == "weights":
            assert self.host is not None, "--clip-doc-scope weights: host-offload FTR only"
            self.log(f"qad357: clip-doc {self.a.clip_doc} on the freed tensors' segment gradients only (scales unclipped per document); clip-gnorm {self.a.clip_gnorm} global")

    def scales_step(self, *args, **kw):
        """the scale groups' lr from the scales' own schedule, then their Adam step"""
        for g in self.opt.param_groups: g["lr"] = self.lr_s * g.get("base", self.a.lr) / self.a.lr
        return self._opt_step(*args, **kw)

    def run_group(self, ss, lr):
        if self.slr is not None: self.lr_s = self.slr(int(ss[0]))
        self.lr_w = lr * (self.free_base / self.a.lr if self.host is not None else 1.0)
        out = super().run_group(ss, lr)
        if self.d.rank == 0 and not self.a.measure_only:
            with open(os.path.join(self.a.out, "lr357.jsonl"), "a") as f:
                f.write(json.dumps({"step": int(ss[-1]) + 1, "lr_w": self.lr_w if self.host is not None else None,
                                    "lr_s": self.lr_s if self.slr is not None else lr}) + "\n")
        return out

    def clip_seg_host(self, snap, m, N):
        if self.a.measure_only: return self.measure_seg357(snap, m, N)
        if self.a.clip_doc_scope != "weights": return super().clip_seg_host(snap, m, N)
        f = 1.0                                              # qad326's rule, the freed tensors' segment gradient only
        u = math.sqrt(self.host.seg_sqnorm()) * N / max(m, 1); h = self.seg_hist
        if len(h) >= 32:
            thr = self.a.clip_doc * float(np.median(h))
            if u > thr: f = thr / u; self.nclip_doc += 1
        h.append(u)
        if len(h) > 2000: del h[0]
        return 1.0 if self.a.no_clip_doc else f

    # ---- B_noise of scales + weights (--measure-only) ----
    @torch.no_grad()
    def measure_setup(self):
        super().measure_setup()                               # qad347: asserts, masters (--measure-from), host step -> measure_step
        a, H = self.a, self.host; m = a.sketch_m; t0 = time.time()
        assert a.clip_gnorm == 0, "qad357 --measure-only: --clip-gnorm 0 (the scales' step gradient is recorded unclipped)"
        self.opt.step = lambda *x, **k: None                  # the scales are never updated
        self.sP = [(n, p) for n, p in zip(self.names, self.P) if id(p) not in self.fids]
        self.s_tot = sum(p.numel() for _, p in self.sP)
        for p in H.p: assert p.numel() % m == 0, f"--sketch-m {m} does not divide {tuple(p.shape)}"
        self.sk_sign = [qad350.make_signs(p.numel(), a.sketch_seed + j) for j, p in enumerate(H.p)]
        self.inv_w = self.inv_s = None
        if a.bn_adam_from:
            z = torch.load(a.bn_adam_from, weights_only=False, map_location="cpu", mmap=True)["snap"]
            hs = z["free_host"]["opt"]["state"]
            self.inv_w = [adam_inv(hs[j], a.beta2, a.eps) for j in range(len(H.p))]
            for iv, p in zip(self.inv_w, H.p): assert iv.shape == p.shape, (iv.shape, p.shape)
            pos = {n: j for j, n in enumerate(z["opt_order"])}
            miss = [n for n, _ in self.sP if n not in pos or pos[n] not in z["opt"]["state"]]
            assert not miss, f"--bn-adam-from: no Adam state for {len(miss)} scale vectors, e.g. {miss[:3]}"
            self.inv_s = torch.cat([adam_inv(z["opt"]["state"][pos[n]], a.beta2, a.eps).reshape(-1) for n, _ in self.sP])
            assert self.inv_s.numel() == self.s_tot
            self.inv_s.numpy().tofile(os.path.join(a.out, "bn357-s-inv.f32"))
            del z
        self.bn_prev = None; self.bn_n = 0; self.bn_t = 0.0; self.bn_doc = {}
        self.bn_w = os.path.join(a.out, "bn357-w.f32"); self.bn_s = os.path.join(a.out, "bn357-s.f32"); self.bn_meta = os.path.join(a.out, "bn357.jsonl")
        assert not any(os.path.exists(p) for p in (self.bn_w, self.bn_s, self.bn_meta)), "qad357: fresh measurement runs only (bn357.* exist)"
        json.dump({"m": m, "seed": a.sketch_seed, "keys": list(self.keys), "shapes": [list(p.shape) for p in H.p], "adam_from": a.bn_adam_from, "beta2": a.beta2, "eps": a.eps,
                   "scales": [[n, p.numel()] for n, p in self.sP], "s_tot": self.s_tot,
                   "w_layout": "per document: raw sketches [len(keys), m] then (if adam_from) Adam-metric sketches [len(keys), m], fp32",
                   "s_layout": "per document: the exact KL-sum gradient of the scale vectors in 'scales' order, fp32 [s_tot]",
                   "gradient": "KL-sum gradient of the document (windows summed; weights from bf16 window grads, scales fp32)"},
                  open(os.path.join(a.out, "bn357-info.json"), "w"), indent=1)
        self.log(f"qad357 measure: {len(self.sP)} scale vectors ({self.s_tot / 1e6:.2f} M values, exact per document) + {len(H.p)} freed tensors "
                 f"(sketch m {m}{', raw + Adam metric' if self.inv_w is not None else ', raw only'}); signs in {time.time() - t0:.1f} s")

    @torch.no_grad()
    def measure_seg357(self, snap, m_, N):
        """one segment: the freed tensors' bf16 window gradient (as qad350) and the scales' window gradient (grad - snapshot) into the document's host sums"""
        H = self.host; rec = self.seg_buf[-1]; sc = N / max(m_, 1)
        sq = [float(torch.linalg.vector_norm(p.grad, dtype=torch.float32)) ** 2 * sc * sc if p.grad is not None else 0.0 for p in H.p]
        it, n_doc = rec["it"], rec["n_doc"]
        self.meas_seg.append({"it": it, "a": rec["a"], "b": rec["b"], "rows": int(m_), "sq": sq})
        d = self.bn_doc.get(it)
        if d is None:
            d = self.bn_doc[it] = {"v": [torch.zeros(p.shape, dtype=torch.float32) for p in H.p], "s": torch.zeros(self.s_tot, dtype=torch.float32),
                                   "rows": 0, "segs": 0, "first_step": rec["step"], "a0": rec["a"]}
        if m_:
            for j, p in enumerate(H.p):
                if p.grad is not None: d["v"][j].add_(p.grad.detach().to("cpu", torch.bfloat16).float(), alpha=N)
            parts = []
            for (_, p), s0 in zip(self.sP, snap):
                g = p.grad
                parts.append(torch.zeros(p.numel(), device=p.device) if g is None else (g - s0 if s0 is not None else g).reshape(-1).float())
            d["s"].add_(torch.cat([x.cpu() for x in parts]), alpha=N)
        d["rows"] += int(m_); d["segs"] += 1
        if rec["b"] >= n_doc: self.bn_finish(it, rec)
        return 1.0

    @torch.no_grad()
    def bn_finish(self, it, rec):
        """a finished document -> sketches, exact squares, the scales' row (files); also called from measure_step for a document whose LAST segment had no
        scored rows (qad343 does not call clip_seg_host for those)"""
        d = self.bn_doc.pop(it)
        t0 = time.time(); M = self.a.sketch_m
        skr = [qad350.sketch(v, s, M) for v, s in zip(d["v"], self.sk_sign)]
        r = {"n": self.bn_n, "it": it, "g": rec["g"], "i": rec["i"], "rows": d["rows"], "windows": d["segs"], "steps": [d["first_step"], rec["step"]], "from": d["a0"],
             "sq_w": [qad350.dot(v, v) for v in d["v"]], "sk_sq_w": [float(x.double().pow(2).sum()) for x in skr], "sq_s": float(d["s"].double().pow(2).sum())}
        out = [torch.cat(skr)]
        if self.inv_w is not None:
            ska = [scaled_sketch(v, iv, s, M) for v, iv, s in zip(d["v"], self.inv_w, self.sk_sign)]
            r["sq_w_adam"] = [scaled_sq(v, iv) for v, iv in zip(d["v"], self.inv_w)]; r["sk_sq_w_adam"] = [float(x.double().pow(2).sum()) for x in ska]
            r["sq_s_adam"] = scaled_sq(d["s"], self.inv_s); out.append(torch.cat(ska))
        if self.bn_prev is not None and self.bn_n % qad350.CHECK_EVERY == 0:
            pv, ps, pn = self.bn_prev
            r["chk"] = {"prev_n": pn, "dot": [qad350.dot(v, w) for v, w in zip(d["v"], pv)], "sk_dot": [float((x.double() * y.double()).sum()) for x, y in zip(skr, ps)]}
        with open(self.bn_w, "ab") as f: f.write(torch.cat(out).numpy().tobytes())
        with open(self.bn_s, "ab") as f: f.write(d["s"].numpy().tobytes())
        with open(self.bn_meta, "a") as f: f.write(json.dumps(r) + "\n")
        self.bn_prev = (d["v"], skr, self.bn_n) if (self.bn_n + 1) % qad350.CHECK_EVERY == 0 else None; self.bn_n += 1; self.bn_t += time.time() - t0
        if self.bn_n % 100 == 0: self.log(f"qad357 measure: {self.bn_n} documents, {self.bn_t:.0f} s host time so far, open documents {len(self.bn_doc)}")

    @torch.no_grad()
    def measure_step(self, lr, f):
        """qad347's step record (+ the scales' exact step gradient |G_step|^2 = the step's row-mean gradient, unclipped with --clip-gnorm 0)"""
        for rec in self.seg_buf:                               # documents whose last segment had no scored rows
            if rec.get("grad") and rec["rows"] == 0 and rec["b"] >= rec["n_doc"] and rec["it"] in self.bn_doc: self.bn_finish(rec["it"], rec)
        S_sq = sum(float(p.grad.double().pow(2).sum()) for _, p in self.sP if p.grad is not None)
        H = self.host; H.wait()
        rows = sum(x["rows"] for x in self.meas_seg)
        self.meas_rec({"kind": "step", "step": int(getattr(self, "_step_no", 0)), "rows": rows, "segs": self.meas_seg, "G_sq": [qad347sqn(a_) for a_ in H.acc],
                       "S_sq": S_sq, "open_docs": len(self.bn_doc)})
        self.meas_seg = []
        for m, a_ in zip(H.m, H.acc): m.grad = None; a_.zero_()


def qad347sqn(t): return qad349.qad347.sqn(t)


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--scales-lr", type=float, default=0.0, help="w357: the scale vectors' own peak lr (V1.1 heal schedule); 0 = the main schedule")
    ap.add_argument("--scales-warmup", type=int, default=8, help="w357: the scales' warmup (optimizer steps)")
    ap.add_argument("--scales-decay-frac", type=float, default=0.2, help="w357: the scales' linear decay over the last F of the budget's rows")
    ap.add_argument("--clip-doc-scope", choices=("all", "weights"), default="all", help="w357: clip-doc on scales + weights (qad326) or the freed weights only")
    ap.add_argument("--bn-adam-from", default=None, help="w357 --measure-only: a joint state.pt whose Adam v defines the Adam metric")
    return ap


_build_data = Q.build_data


def build_data(a, d, log):
    """qad349's streams on a plan231 plan (w357, lead-approved): the rotation regroups the plan231 stream steps (branch roles and stream ids kept: a window keeps
    its stream index, so branch snapshots stay per stream); heal arms (no --free-key) may use the streams too. Otherwise qad349.build_data unchanged."""
    if not (a.streams_in_flight and (a.plan231 or not a.free_key)): return _build_data(a, d, log)
    N = a.streams_in_flight; K = a.windows_per_step or N
    assert a.V == N, f"qad357 streams on plan231 / heal: --V must equal --streams-in-flight ({a.V} vs {N})"
    assert 1 <= K <= N and (a.rotate or K == N) and a.split_layers and not (a.plan_ext or a.cont or a.accum > 1 or a.block_frac)
    if not a.rotate: return qad349._build_data(a, d, log)
    kv_tok, gdn = qad349.state_bytes_model(a.model)
    orig = Q.D.plan

    def plan(items, order, V, Qn, **kw):
        steps = orig(items, order, V, Qn, **kw)
        new, summ, model = qad349.rotate_plan(steps, items, K, a.park_host_gb * qad349.GIB, kv_tok, gdn)
        qad349.MODEL_B[0] = model
        log(f"qad357 rotate (plan231 {a.plan231}): {summ['plan_steps_in']} plan steps of {V} x {Qn} -> {summ['opt_steps']} optimizer steps of up to {K} windows "
            f"({json.dumps(summ['windows_per_step'])}); park cap {a.park_host_gb} GiB: waits {summ['waits']}, forced {summ['forced']}, peak reserved {summ['peak_reserved_gib']:.2f} GiB")
        if d.rank == 0: json.dump(summ, open(os.path.join(a.out, "plan349.json"), "w"))
        return new

    Q.D.plan = plan
    try: return qad349._build_data(a, d, log)                 # qad345's build_data (--fe-docs) -> ... -> qad220
    finally: Q.D.plan = orig


Q.Trainer, Q.parser, Q.build_data = Trainer, parser, build_data

if __name__ == "__main__":
    Q.main()
