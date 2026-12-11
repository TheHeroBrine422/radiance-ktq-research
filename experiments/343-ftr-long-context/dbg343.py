#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dbg343.py ref|new OUT [trainer args] (w343) -- what the logged / clipping gradient norm contains on each path: runs qad323 (ref: the finals loop, FTR tensors as
on-card fp32 masters) or qad343 (new: host offload) with the optimizer steps wrapped to log, before every step, the gradient norm of each Adam group (scales, the
':m' freed tensors) and, on the new path, the host accumulators' norm; also the number of parameters with a gradient. Lines 'DBG343 {...}' in the trainer log."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
mode = sys.argv.pop(1)
if mode == "ref":
    sys.path.insert(0, os.path.join(HERE, "..", "323-break-queue")); import qad323 as M; Q = M.Q
else:
    sys.path.insert(0, HERE); import qad343 as M; Q = M.Q
import torch

_Base = Q.Trainer


class Trainer(_Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        names = {id(p): n for n, p in zip(self.names, self.P)}
        step0 = self.opt.step

        def step(*a_, **k_):
            rec = {"mode": mode, "groups": []}
            for g in self.opt.param_groups:
                sq = 0.0; nk = 0; free = 0
                for p in g["params"]:
                    if p.grad is not None: sq += float(p.grad.double().pow(2).sum()); nk += 1
                    free += int(names.get(id(p), "").endswith(":m"))
                rec["groups"].append({"n_params": len(g["params"]), "with_grad": nk, "free": free, "norm": math.sqrt(sq), "lr": g["lr"]})
            H = getattr(self, "host", None)
            if H is not None: rec["host_acc_norm"] = math.sqrt(sum(float(x.double().pow(2).sum()) for x in H.acc))
            rec["gnorm_logged"] = getattr(self, "gnorm", None)
            self.log("DBG343 " + json.dumps(rec))
            return step0(*a_, **k_)
        self.opt.step = step


Q.Trainer = Trainer
Q.main()
