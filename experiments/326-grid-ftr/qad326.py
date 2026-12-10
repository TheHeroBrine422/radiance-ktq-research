#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad326.py (w326) = qad323.py with --free-offload host: the freed tensors' fp32 master, gradient accumulator and Adam state live in host memory, so that 8 freed
tensors (4 MLP down_proj + 4 mixer writers, ~482 M weights) fit beside the trainer on one 32 GB card.

Measured (w326 memory probe, round 1 at V 12): qad323's layout (fp32 master + fp32 grad + clip-doc snapshot + Adam state on the card) OOMs at the first backward, and
so does moving only the Adam state to the host (30.3 GiB allocated, the student alone is 25.35 GiB). In `host` mode the card holds only
  W   the bf16 forward weight (a Parameter; = bf16(master), the very tensor qad323's FreeLinear computes with W.to(bf16)),
  dW  one segment's bf16 gradient (autograd's grad of the bf16 weight: the same values qad323 casts to fp32 and adds to its accumulator).
After each segment's backward the segment gradient goes to the host (pinned bf16 buffer) and is added into the fp32 accumulator there (a worker thread: overlaps the
next segment), with the clip-doc factor applied. The step's global norm (clip-gnorm) covers the scales and the host accumulators; the scales' Adam runs on the card as
before, the freed tensors' Adam on the host (same betas / eps; lr = the ':m' group's schedule), then bf16(master) is copied to the card. Same math as qad323 up to float
summation order (the rounding-level tier). Supported: one process, the default segment loop, --clip-doc > 0 (the w316 recipe); asserts otherwise.
grad0.json (w323 Amendment 2) is written from the first step's raw segment gradients (host accumulated).

State files: state.pt carries the host Adam state + fp32 masters (key "free_host"); ckpt-*/params.pt carries the bf16 card copy (':m'; requant323 reads ':m' as bf16).
A state.pt of one mode does not resume in another. --free-offload none = qad323 unchanged."""
import contextlib, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import numpy as np
import torch
import torch.nn.functional as F
import qad323                      # noqa: E402  (patches qad220: free keys, eval sets, bf16 windows, tail options)
Q = qad323.Q
BF = torch.bfloat16
MODE = ["none"]


class FreeLinearHost(torch.nn.Module):
    """--free-offload host: dense trunk linear y = x @ W^T, W a bf16 Parameter on the card (the fp32 master lives on the host)"""
    def __init__(self, key, w0_bf16, dev):
        super().__init__()
        self.key = key
        self.W = torch.nn.Parameter(w0_bf16.to(dev).to(BF))
        self.out_features, self.in_features = self.W.shape
        self.k, self.n = self.in_features, self.out_features
        self.r = self.c = None

    def forward(self, x):
        return F.linear(x, self.W)


_orig_FreeLinear = qad323.FreeLinear
qad323.FreeLinear = lambda key, w0, dev: FreeLinearHost(key, w0, dev) if MODE[0] == "host" else _orig_FreeLinear(key, w0, dev)


class HostFree:
    """the freed tensors' host side: fp32 masters, fp32 gradient accumulators, Adam state; two pinned bf16 segment buffers per tensor (double-buffered D2H)"""
    def __init__(self, params, betas, eps, log):
        self.p = params
        self.m = [p.detach().to("cpu", torch.float32).pin_memory().requires_grad_(True) for p in params]
        self.acc = [torch.zeros_like(m, requires_grad=False) for m in self.m]
        self.buf = [[torch.empty(p.shape, dtype=BF).pin_memory() for p in params] for _ in range(2)]
        self.fut = [None, None]; self.k = 0
        self.g0 = None
        self.pool = ThreadPoolExecutor(1)
        self.opt = torch.optim.Adam([{"params": self.m}], lr=1e-4, betas=betas, eps=eps, fused=True)       # the fused CPU kernel: one pass (foreach: ~3x slower here)
        self.t = {"flush_wait": 0.0, "flush_copy": 0.0, "norm": 0.0, "adam": 0.0, "upload": 0.0, "step_wait": 0.0}
        n = sum(m.numel() for m in self.m)
        log(f"--free-offload host: {n / 1e6:.0f} M freed weights; host fp32 master + accumulator + 2 Adam states + 2 bf16 buffers = {(16 + 4) * n / 2**30:.2f} GiB "
            f"(+ {4 * n / 2**30:.2f} GiB for grad0 on the first step); on the card only the bf16 weights ({2 * n / 2**30:.2f} GiB) and one segment's bf16 gradient")

    def seg_sqnorm(self):
        return sum(float(torch.linalg.vector_norm(p.grad, dtype=torch.float32)) ** 2 for p in self.p if p.grad is not None)

    def flush(self, f):
        """the segment's bf16 gradients (on the card) -> host, added to the accumulators x f (the clip-doc factor); p.grad = None"""
        if all(p.grad is None for p in self.p): return
        k = self.k; self.k ^= 1; t0 = time.time()
        if self.fut[k] is not None: self.fut[k].result()
        t1 = time.time(); self.t["flush_wait"] += t1 - t0
        bk = self.buf[k]; live = []
        for j, p in enumerate(self.p):
            if p.grad is None: continue
            bk[j].copy_(p.grad, non_blocking=True); live.append(j)
        torch.cuda.current_stream().synchronize()
        for p in self.p: p.grad = None
        self.t["flush_copy"] += time.time() - t1
        g0 = self.g0

        def add():
            for j in live:
                if g0 is not None: g0[j].add_(bk[j])
                self.acc[j].add_(bk[j], alpha=f)
        self.fut[k] = self.pool.submit(add)

    def wait(self):
        for k in (0, 1):
            if self.fut[k] is not None: self.fut[k].result(); self.fut[k] = None

    def sqnorm(self):
        t0 = time.time(); self.wait(); t1 = time.time(); self.t["step_wait"] += t1 - t0
        r = sum(float((c.double() ** 2).sum()) for a in self.acc for c in a.split(512)); self.t["norm"] += time.time() - t1   # fp64 in chunks (torch's CPU fp32 vector_norm is ~1 % low at 89 M elements; fp64 vector_norm is 4x slower)
        return r

    @torch.no_grad()
    def step(self, lr, f):
        self.wait()
        for m, a in zip(self.m, self.acc):
            if f != 1.0: a.mul_(f)
            m.grad = a
        self.opt.param_groups[0]["lr"] = lr
        t0 = time.time(); self.opt.step(); t1 = time.time(); self.t["adam"] += t1 - t0
        for j, (p, m) in enumerate(zip(self.p, self.m)):
            self.buf[0][j].copy_(m); p.copy_(self.buf[0][j], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        for m, a in zip(self.m, self.acc): m.grad = None; a.zero_()
        self.t["upload"] += time.time() - t1

    def state(self):
        """references, not copies (the snapshot is written to state.pt at once)"""
        return {"opt": self.opt.state_dict(), "master": list(self.m)}

    @torch.no_grad()
    def load(self, z):
        for m, v in zip(self.m, z["master"]): m.copy_(v)
        self.opt.load_state_dict(z["opt"])
        for st in self.opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.dim() > 0 and not v.is_pinned(): st[k] = v.pin_memory()
        for j, (p, m) in enumerate(zip(self.p, self.m)): self.buf[0][j].copy_(m); p.copy_(self.buf[0][j])
        torch.cuda.current_stream().synchronize()


class Trainer(qad323.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.host = None
        fls = getattr(self.stu, "free", [])
        if MODE[0] == "none" or not fls: return
        a = self.a
        assert self.d.world == 1 and not self.stage_mode and not self.w225 and self.tap is None and self.loc is None, "--free-offload host: one process, the default segment loop"
        assert not self.lo and not self.pin and self.fmask is None and a.prompt_weight == 0 and Q.HARD[0] == 0 and a.clip_doc > 0, "--free-offload host: no LoRA / mask / prompt weight / hard rows; --clip-doc > 0"
        assert qad323.TAIL[0] is None, "--free-offload host: no tail-safe objective (--seg-kl-cap / --worst-weight)"
        ids = {id(fl.W) for fl in fls}
        g_free = [g for g in self.opt.param_groups if any(id(p) in ids for p in g["params"])]
        assert len(g_free) == 1 and all(id(p) in ids for p in g_free[0]["params"]), "the ':m' group must hold exactly the freed tensors"
        self.free_base = g_free[0]["base"]
        self.opt.param_groups.remove(g_free[0])
        self.fids = ids
        self.host = HostFree([fl.W for fl in fls], (0.9, a.beta2), a.eps, self.log)
        self.keys = [fl.key for fl in fls]

    def opt_order(self):
        n = super().opt_order()
        return n if self.host is None else [x for x in n if not x.endswith(":m")]

    def snapshot(self):
        z = super().snapshot()
        if self.host is not None: z["free_host"] = self.host.state()
        return z

    def restore(self, z):
        super().restore(z)
        if self.host is not None:
            assert "free_host" in z, "--free-offload host: this state file has no host state (another mode)"
            self.host.load(z["free_host"])

    def clip_seg_host(self, snap, m, N):
        """qad220's clip_seg over the scales (grad - snapshot) + the freed tensors (their grad IS the segment's: it is flushed after every segment); returns the factor"""
        f = 1.0
        with torch.no_grad():
            dl = [p.grad - (s0 if s0 is not None else 0.0) if p.grad is not None else None for p, s0 in zip(self.Ps, snap)]
            nrm = math.sqrt(sum(float((x.float() ** 2).sum()) for x in dl if x is not None) + self.host.seg_sqnorm()); u = nrm * N / max(m, 1)
            h = self.seg_hist
            if len(h) >= 32:
                thr = self.a.clip_doc * float(np.median(h))
                if u > thr:
                    f = thr / u; self.nclip_doc += 1
                    for p, s0, x in zip(self.Ps, snap, dl):
                        if x is not None: p.grad = (s0 if s0 is not None else 0.0) + f * x
            h.append(u)
            if len(h) > 2000: del h[0]
        return f

    def run_group(self, ss, lr):
        """qad220's run_group (default loop, one process) with the freed tensors' gradients flushed to the host after every segment"""
        if self.host is None: return super().run_group(ss, lr)
        a, stu, H = self.a, self.stu, self.host
        self.Ps = [p for p in self.P if id(p) not in self.fids]
        for g in self.opt.param_groups: g["lr"] = lr * g.get("base", a.lr) / a.lr
        self.opt.zero_grad(set_to_none=True)
        for p in H.p: p.grad = None
        g0_new = not os.path.exists(self.g0_path)
        if g0_new: H.g0 = [torch.zeros_like(m, requires_grad=False) for m in H.m]
        N = sum(self.step_rows(s_) for s_ in ss)
        acc = torch.zeros(2 * len(self.tags) + 2, dtype=torch.float64)
        t0 = time.time()
        self.nclip_doc = 0
        for s, sid in [(s_, q_) for s_ in ss for q_ in self.mine]:
            for (it, sa, sb) in self.steps[s][sid]:
                gi, i = self.C.items[it][0], self.C.items[it][1]
                prev = None
                snap = [None if p.grad is None else p.grad.detach().clone() for p in self.Ps]
                if sa > 0:
                    k = self.states.get(sid); z_ = self.branch_in(sid, it, sa)
                    if z_ is not None: prev = Q.to_dev(z_, self.dev)
                    elif k is not None and k[0] == it and k[1] == sa: prev = Q.to_dev(k[2], self.dev)
                    else: prev = Q.prefix_state(stu, self.C.g, (gi, i), sa, a.len); acc[-1] += sa
                gctx = torch.no_grad() if self.is_hist(it) else contextlib.nullcontext()
                gctx.__enter__()
                kl, m, nxt = Q.seg_loss(stu, self.C.g, (gi, i), sa, sb, prev)
                if m: (kl / N).backward()
                gctx.__exit__(None, None, None)
                f = self.clip_seg_host(snap, m, N) if m else 1.0
                H.flush(f)
                t = self.tix[self.C.tags[gi]]; acc[2 * t] += float(kl); acc[2 * t + 1] += m
                n_doc = self.C.items[it][2]
                if self.branch_out(sid, it, sb, n_doc, lambda: Q.to_cpu(nxt)): pass
                elif sb < n_doc: self.states[sid] = (it, sb, Q.to_cpu(nxt))
                else: self.states.pop(sid, None)
                del prev, nxt, snap
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).double().cpu() for p in self.Ps] + [acc])
        nflat = sum(p.numel() for p in self.Ps)
        self.d.allsum(flat)
        hs = H.sqnorm()
        if g0_new:                                              # w323 Amendment 2: the first step's summed raw gradient per freed tensor
            rec = {}
            for key, g, w in zip(self.keys, H.g0, H.m):
                rn = (g ** 2).sum(1); tot = float(rn.sum()); top = max(1, int(round(0.01 * rn.numel())))
                rec[key] = {"frob": tot ** 0.5, "top1pct_row_share": float(rn.topk(top).values.sum()) / max(tot, 1e-30), "rows": int(rn.numel()), "w_frob": float(w.detach().norm())}
            json.dump({"plan_steps": [int(x) for x in ss], "lr": float(lr), "per_key": rec}, open(self.g0_path + ".part", "w")); os.replace(self.g0_path + ".part", self.g0_path)
            self.log(f"grad0: {json.dumps(rec)}"); H.g0 = None
        self.gnorm = math.sqrt(float(flat[:nflat].norm()) ** 2 + hs)
        self.clip = None; fc = 1.0
        if a.clip_gnorm > 0:
            fc, thr = Q.clip_factor(self.gn_hist, self.gnorm, a.clip_gnorm)
            self.gn_hist.append(self.gnorm)
            if fc < 1.0: flat[:nflat] *= fc; self.clip = (fc, thr)
        o = 0
        for p in self.Ps:
            n = p.numel(); p.grad = flat[o:o + n].view_as(p).to(p.device, torch.float32); o += n
        accs = flat[o:]
        self.opt.step()
        H.step(lr * self.free_base / a.lr, fc)
        self.host_t = {k: round(v, 2) for k, v in H.t.items()}; self.log(f"host times (cumulative s): {json.dumps(self.host_t)}, step wall {time.time() - t0:.1f} s, torch threads {torch.get_num_threads()}")
        with torch.no_grad():
            for p in self.scal: p.clamp_(-a.trust, a.trust)
        return accs, time.time() - t0


_orig_parser = Q.parser


def parser():
    ap = _orig_parser()
    ap.add_argument("--free-offload", default="none", choices=("none", "host"), help="w326: where the freed tensors' fp32 master / grad accumulator / Adam state live (see the header)")
    return ap


_orig_build = Q.build_student


def build_student(a, dev, log, **kw):
    MODE[0] = getattr(a, "free_offload", "none")
    return _orig_build(a, dev, log, **kw)


Q.build_student, Q.Trainer, Q.parser = build_student, Trainer, parser

if __name__ == "__main__":
    Q.main()
