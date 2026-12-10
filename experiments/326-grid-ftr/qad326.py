#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad326.py (w326) = qad323.py with --free-offload MODE: the freed tensors' Adam step runs on the host, so that 8 freed tensors (4 MLP down_proj + 4 mixer writers,
~482 M weights) fit beside the trainer on one 32 GB card.
  none   qad323 unchanged (the fp32 master, its grad and its Adam state on the card)
  adam   the fp32 master and its grad stay on the card; the Adam state (exp_avg, exp_avg_sq) and an fp32 copy of the master live in pinned host memory: after the
         trainer's (clipped, all-reduced) gradient is set, the free tensors' grads go to the host, a host Adam (same betas / eps / lr schedule as the ':m' group) updates
         the host master, which is copied back to the card. Same math as `none` (up to Adam's float order).
State files: state.pt carries the host Adam state and the host fp32 masters (key "free_host"); ckpt-*/params.pt carries the card master (':m', fp32; requant323 reads it as bf16). A state.pt of one mode does not resume in another."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue"))
import torch
import qad323                      # noqa: E402  (patches qad220: free keys, eval sets, bf16 windows, tail options)
Q = qad323.Q

MODE = ["none"]


class HostAdam:
    """the freed tensors' Adam on the host: fp32 masters + Adam state in pinned memory; step() reads the card params' .grad (already clipped / summed by run_group)"""
    def __init__(self, params, master0, betas, eps, log):
        self.p = params
        self.m = [w.detach().to("cpu", torch.float32).pin_memory() for w in master0]
        for x in self.m: x.requires_grad_(True)
        self.g = [torch.empty_like(x).pin_memory() for x in self.m]
        self.opt = torch.optim.Adam([{"params": self.m}], lr=1e-4, betas=betas, eps=eps, foreach=True)
        log(f"--free-offload {MODE[0]}: host Adam over {sum(x.numel() for x in self.m) / 1e6:.0f} M weights (pinned: masters + grads + 2 Adam states = "
            f"{4 * 4 * sum(x.numel() for x in self.m) / 2**30:.2f} GiB)")

    @torch.no_grad()
    def step(self, lr):
        for p, g in zip(self.p, self.g):
            if p.grad is None: g.zero_()
            else: g.copy_(p.grad, non_blocking=True)
        torch.cuda.synchronize()
        for p, m, g in zip(self.p, self.m, self.g):
            m.grad = g; p.grad = None
        self.opt.param_groups[0]["lr"] = lr
        self.opt.step()
        for p, m in zip(self.p, self.m): p.copy_(m, non_blocking=True)
        torch.cuda.synchronize()

    def state(self):
        """references, not copies (the snapshot is written to state.pt at once; a copy would add ~6 GB of host RAM a save)"""
        return {"opt": self.opt.state_dict(), "master": list(self.m)}

    @torch.no_grad()
    def load(self, z):
        for m, v in zip(self.m, z["master"]): m.copy_(v)
        self.opt.load_state_dict(z["opt"])
        for st in self.opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.dim() > 0 and not v.is_pinned(): st[k] = v.pin_memory()
        for p, m in zip(self.p, self.m): p.copy_(m)


class Trainer(qad323.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.host = None
        fls = getattr(self.stu, "free", [])
        if MODE[0] == "none" or not fls: return
        ids = {id(fl.W) for fl in fls}
        g_free = [g for g in self.opt.param_groups if any(id(p) in ids for p in g["params"])]
        assert len(g_free) == 1 and all(id(p) in ids for p in g_free[0]["params"]), "the ':m' group must hold exactly the freed tensors"
        self.free_base = g_free[0]["base"]
        self.opt.param_groups.remove(g_free[0])
        self.host = HostAdam([fl.W for fl in fls], [fl.W for fl in fls],     # the masters start at the card copy (= the ORIGINAL weight, FreeLinear)
                             (0.9, self.a.beta2), self.a.eps, self.log)

    def run_group(self, ss, lr):
        if self.host is None: return super().run_group(ss, lr)
        own = self.opt.__dict__.get("step"); step0 = self.opt.step      # the scales' Adam step on the card, then the freed tensors' on the host (run_group calls opt.step once, after the clip)
        self.opt.step = lambda *x, **k: (step0(*x, **k), self.host.step(lr * self.free_base / self.a.lr))[0]
        try: return super().run_group(ss, lr)
        finally:
            if own is None: del self.opt.step
            else: self.opt.step = own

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
            assert "free_host" in z, "--free-offload: this state file has no host Adam state (another mode)"
            self.host.load(z["free_host"])


_orig_parser = Q.parser


def parser():
    ap = _orig_parser()
    ap.add_argument("--free-offload", default="none", choices=("none", "adam"), help="w326: where the freed tensors' Adam state / fp32 master live (see the header)")
    return ap


_orig_main_build = Q.build_student


def build_student(a, dev, log, **kw):
    MODE[0] = getattr(a, "free_offload", "none")
    return _orig_main_build(a, dev, log, **kw)


Q.build_student, Q.Trainer, Q.parser = build_student, Trainer, parser

if __name__ == "__main__":
    Q.main()
