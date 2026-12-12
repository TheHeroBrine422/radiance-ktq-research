#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad351.py (w351, INDEX #339) = qad349.py plus the train-side chat monitor, the one monitor that may stop a run (RULES.md stage 2). Training numerics are
qad349's: without --monitor-chat it is qad349 unchanged.

  --monitor-chat NAME=GOLDEN@DOCS.json   with every fixed eval (step 0 and each --snap-at checkpoint in w351's runs): each listed document's first
                          --monitor-chat-len tokens (default 4096), scored rows of the golden's gen mask -> OUT/mon351-NAME.jsonl (step, pooled KL, per-doc sums and rows).
  --abort-ratio R, --abort-consec C      abort when the pooled KL / the run's step-0 value >= R (default 2.0) at C (default 2) consecutive monitors after step 0:
                          OUT/ABORT351.json (the monitor history) and OUT/STOP are written; qad220's loop then saves state.pt at the end of that step and exits rc 0.
                          The history is read back from the jsonl, so a resumed run keeps its step-0 reference. 0 = no abort.

The --monitor2 LC-A 4k monitor (qad349) stays report-only."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "349-interleave"))
import torch
import qad349                     # noqa: E402  (patches qad347 -> qad345 -> qad343 -> qad326 -> qad323 -> qad220)
Q = qad349.Q


def abort_check(hist, ratio, consec):
    """hist = [(step, pooled KL)] in file order (later duplicates of a step win). Returns (fire, ratios after step 0)"""
    by = {}
    for s, kl in hist: by[s] = kl
    steps = sorted(by)
    if not steps or steps[0] != 0 or ratio <= 0: return False, []
    r = [(s, by[s] / by[0]) for s in steps[1:]]
    run = 0
    for _, x in r:
        run = run + 1 if x >= ratio else 0
        if run >= consec: return True, r
    return False, r


class Trainer(qad349.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        a = self.a; self.mc = None
        if a.monitor_chat:
            nm, _, rest = a.monitor_chat.partition("="); gd, _, dj = rest.partition("@")
            self.mc = (nm, Q.D.Gold(gd), [int(x) for x in json.load(open(dj))])
            rule = f"abort at ratio >= {a.abort_ratio} on {a.abort_consec} consecutive monitors" if a.abort_ratio > 0 else "no abort"
            self.log(f"qad351 --monitor-chat {nm}: {len(self.mc[2])} docs of {gd}, first {a.monitor_chat_len} tokens; {rule}")

    @torch.no_grad()
    def fixed(self, fe):
        z = super().fixed(fe)
        if self.mc is not None and self.d.rank == 0:
            nm, g, idx = self.mc; sums, ns = [], []
            for i in idx:
                n = min(self.a.monitor_chat_len, g.ntok(i))
                kl, m = Q.seg_loss(self.stu, [g], (0, i), 0, n, None)[:2]
                sums.append(round(float(kl), 6)); ns.append(int(m))
            st = int(getattr(self, "_step_no", 0)); kl = sum(sums) / max(1, sum(ns))
            p = os.path.join(self.a.out, f"mon351-{nm}.jsonl")
            with open(p, "a") as f: f.write(json.dumps({"step": st, "kl": kl, "docs": idx, "sums": sums, "n": ns}) + "\n")
            hist = [(r["step"], r["kl"]) for r in (json.loads(l) for l in open(p) if l.strip())]
            fire, rat = abort_check(hist, self.a.abort_ratio, self.a.abort_consec)
            self.log(f"qad351 chat monitor at step {st}: {kl:.5f}" + (f" (x{rat[-1][1]:.3f} vs step 0)" if rat else ""))
            if fire and not os.path.exists(os.path.join(self.a.out, "ABORT351.json")):
                json.dump({"step": st, "ratios": rat, "rule": f">= {self.a.abort_ratio} on {self.a.abort_consec} consecutive monitors"},
                          open(os.path.join(self.a.out, "ABORT351.json"), "w"))
                open(os.path.join(self.a.out, "STOP"), "a").close()
                self.log(f"qad351 ABORT: chat monitor ratio >= {self.a.abort_ratio} on {self.a.abort_consec} consecutive monitors (step {st}); STOP written")
        return z


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--monitor-chat", default=None, help="w351: train-side chat monitor NAME=GOLDEN@DOCS.json (drives the abort rule)")
    ap.add_argument("--monitor-chat-len", type=int, default=4096, help="w351: tokens per --monitor-chat document")
    ap.add_argument("--abort-ratio", type=float, default=2.0, help="w351: abort when the chat monitor's pooled KL / step 0 >= this (0 = never)")
    ap.add_argument("--abort-consec", type=int, default=2, help="w351: ... on this many consecutive monitors after step 0")
    return ap


Q.Trainer, Q.parser = Trainer, parser

if __name__ == "__main__":
    Q.main()
