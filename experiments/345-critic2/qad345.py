#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad345.py (w345, INDEX #333) = qad343.py (host-offload FTR / scale heal on qad220's two-card split loop) plus:

  --fe-docs FILE   the fixed eval (monitor) = these calib documents (a JSON list of calib indices; first --len tokens each) instead of --fixed-eval's
                   seeded qad-pool pick (pass --fixed-eval 0). w344's 64-doc monitor (`monitor344.json`, never trained; the finals-corpus plans exclude it).
  --bf16-mlp-only  with qad323's --bf16-layers A-B: only the MLP linears of the window run dense bf16 (the attention / GDN linears stay quantized):
                   X6's early-FFN floor upper bound.
  --trim-cache-gb G  after every optimizer step, torch.cuda.empty_cache() on a card whose caching-allocator reserve exceeds its allocated memory by > G GiB
                   (default 3; 0 = off). Numerics-neutral. Why (w345): the heal plan's deep-trace steps grow the KV buffers step by step (capacity = the carried
                   context), each a new block size, so the reserve creeps up (HC: res_peak 24.1 -> 31.3 GiB on a 31.9 GiB card by step 16 while allocated
                   peaked at 22.8) until a later allocation fails; HC OOM'd twice at steps 15 / 17 on the same trajectory.
  --spike-skip X   also in heal mode (scales only, no host offload): the step is applied, then undone (scales + Adam state restored from a copy taken
                   before the step) when qad343's spike rule fires. Same rule and log (OUT/spike.jsonl) as qad343's host mode.

Everything else is qad343 unchanged (with --plan231 = qad220's mixed-length plan path: the plan's items and stream queues replace the corpus)."""
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "343-ftr-long-context"))
import torch
import qad343                     # noqa: E402  (patches qad326 -> qad323 -> qad220)
Q = qad343.Q


class Trainer(qad343.Trainer):
    def __init__(self, *args, **kw):
        a = args[0]; X = a.spike_skip
        heal = not getattr(a, "free_key", None)
        if heal: a.spike_skip = 0.0                         # qad343 asserts host mode for --spike-skip; heal mode handles it here
        try: super().__init__(*args, **kw)
        finally: a.spike_skip = X
        self.heal_spike = heal and X > 0
        if self.heal_spike: self.log(f"qad345: spike skip {X} in heal mode (step undone from a copy of the scales + Adam state)")

    def trim(self):
        G = getattr(self.a, "trim_cache_gb", 0.0)
        if G <= 0: return
        for k in range(torch.cuda.device_count()):
            r, al = torch.cuda.memory_reserved(k), torch.cuda.memory_allocated(k)
            if r - al > G * 2**30:
                with torch.cuda.device(k): torch.cuda.empty_cache()
                self.n_trim = getattr(self, "n_trim", 0) + 1
                self.log(f"qad345 trim: cuda:{k} reserved {r / 2**30:.2f} GiB, allocated {al / 2**30:.2f} GiB -> empty_cache (trims so far {self.n_trim})")

    def run_group(self, ss, lr):
        out = self._run_group(ss, lr); self.trim(); return out

    def _run_group(self, ss, lr):
        if not self.heal_spike: return super().run_group(ss, lr)
        self._step_no = int(ss[-1]) + 1
        with torch.no_grad(): keep = [p.detach().clone() for p in self.P]
        opt0 = copy.deepcopy(self.opt.state_dict())
        accs, w = super().run_group(ss, lr)
        if self.spike_check(accs):
            with torch.no_grad():
                for p, k in zip(self.P, keep): p.copy_(k)
            self.opt.load_state_dict(opt0)
        del keep, opt0
        return accs, w


_install_bf16 = qad343.qad323.install_bf16


def install_bf16(a, stu, log):
    if getattr(a, "bf16_mlp_only", False):
        lays = set()
        for part in a.bf16_layers.split(","):
            lo, _, hi = part.partition("-"); lays.update(range(int(lo), int(hi or lo) + 1))
        keep = [k for k in stu.qlin if int(k[len(stu.L) + 1:].split(".")[0]) in lays and ".mlp." not in k]
        a.bf16_exclude = ",".join(x for x in [a.bf16_exclude] + keep if x)
        log(f"qad345 --bf16-mlp-only: {len(keep)} non-MLP linears of layers {sorted(lays)} stay quantized")
    return _install_bf16(a, stu, log)


qad343.qad323.install_bf16 = install_bf16
_build_data = Q.build_data


def build_data(a, d, log):
    out = _build_data(a, d, log)
    if a.fe_docs:
        assert not a.fixed_eval, "--fe-docs replaces --fixed-eval (pass --fixed-eval 0)"
        C = out["C"]; gc = [k for k, g in enumerate(C.g) if os.path.realpath(g.d) == os.path.realpath(a.calib)]
        assert len(gc) == 1, "--fe-docs: the calib golden must be in the corpus"
        gc = gc[0]; fe = [int(x) for x in json.load(open(a.fe_docs))]
        trained = {x[1] for x in C.items if x[0] == gc}
        assert not (trained & set(fe)), f"--fe-docs: {len(trained & set(fe))} monitor docs are training items"
        out["fe"] = [(gc, i) for i in fe]
        json.dump(fe, open(os.path.join(a.out, "fixed-eval-docs.json"), "w"))
        log(f"qad345 --fe-docs {a.fe_docs}: fixed eval = {len(fe)} calib docs (first {a.len} tokens), none of them trained")
    return out


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--trim-cache-gb", type=float, default=3.0, help="w345: empty_cache after a step when a card's reserve exceeds allocated by > G GiB (0 = off)")
    ap.add_argument("--bf16-mlp-only", action="store_true", help="w345: with --bf16-layers, only the MLP linears go dense bf16")
    ap.add_argument("--fe-docs", default=None, help="w345: the fixed-eval / monitor calib docs (JSON list); with --fixed-eval 0")
    return ap


Q.Trainer, Q.parser, Q.build_data = Trainer, parser, build_data

if __name__ == "__main__":
    Q.main()
