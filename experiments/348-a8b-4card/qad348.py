#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad348.py (w348, INDEX #336) = qad345.py (host-offload FTR on qad220's naive layer split) plus:

  --split-cards N  (N >= 2; N = 2 is the check of this loop against qad220's on the same layout) the naive split over N cards: one process, one autograd graph, the decoder layers in N equal contiguous
                   blocks (qmodel.Student's own placement for N devices: layer i on card i * N // 64, i.e. 0-15 / 16-31 / 32-47 / 48-63 for N = 4), the
                   token table rows to the first card, final norm + head + loss on the last; the hidden state crosses each card boundary once (its
                   gradient once back). Each attention layer's carried KV lives on its layer's card (qad220's layer_dev = stu.dev_of). Pass it with
                   --split-layers K (any K > 0: it only switches qad220's split / buffered-KV loop on; the boundaries come from N). Without the flag =
                   qad345 unchanged. Why (w348): A8b OOM'd at step 148 in the 245k trace on two cards (card B 25.9 GiB allocated + ~5 GiB outside PyTorch).
  spike-skip resume  qad343's spike rule keeps its per-tag EMA in memory only, so a resumed run re-armed it from scratch (3 steps a tag unguarded).
                   Here, at the first step of a process whose run dir has an OUT/spike.jsonl, the EMA / counts / skip count are replayed from that file's
                   records of the steps before the current one (the last record a step, in step order): the resumed run applies the rule exactly as
                   the uninterrupted run would have.
  OUT/mem348.jsonl   per step: every card's peak allocated / reserved (GiB, since the process start) and free memory (hipMemGetInfo).
Everything else is qad345 (and below it qad343 / qad326 / qad323 / qad220) unchanged."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "345-critic2"))
import torch
import qad345                     # noqa: E402  (patches qad343 -> qad326 -> qad323 -> qad220)
Q = qad345.Q


def run_segment_cards(stu, ids, a, prev=None, ckpt=True, taps=None, loc=None):
    """qad220.run_segment_split over the contiguous layer blocks of stu.dev_of (any number of cards): block j's layers on its card, the hidden state
    moved to the next block's card once. With two blocks this is run_segment_split's code path step for step"""
    assert taps is None and loc is None, "--split-cards: no taps / local MSE"
    cache = Q.SegCacheBuf(prev, getattr(stu, "kv_cap", 0), share=Q.REBUILD[0] > 0)
    if Q.REBUILD[0]: cache.room0 = Q.REBUILD[0]
    blocks, lo = [], 0
    for i in range(1, len(stu.layers) + 1):
        if i == len(stu.layers) or stu.dev_of[i] != stu.dev_of[lo]: blocks.append((lo, i, stu.dev_of[lo])); lo = i
    x = None
    for j, (lo, hi, dev) in enumerate(blocks):
        with Q.devctx(dev):
            x = Q.run_half(stu, stu.embed(ids) if j == 0 else x.to(dev), a, cache, lo, hi, ckpt)
            if j == len(blocks) - 1: h = stu.fnorm(x)[0]
    return h, cache.next


_build_student = Q.build_student


def build_student(a, dev, log, *args, **kw):
    N = getattr(a, "split_cards", 0)
    if N < 2 or kw.get("only") is not None or not isinstance(dev, list): return _build_student(a, dev, log, *args, **kw)
    assert torch.cuda.device_count() >= N, f"--split-cards {N}: {torch.cuda.device_count()} visible cards"
    K = a.split_layers; a.split_layers = 0                    # qmodel.Student: no two-card split -> its N-device placement (layer i on card i * N // NL)
    try: stu = _build_student(a, [f"cuda:{k}" for k in range(N)], log, *args, **kw)
    finally: a.split_layers = K
    torch.cuda.set_device(f"cuda:{N - 1}")                      # as the two-card split: the main thread's current card is the last one (loss, head)
    Q.run_segment_split = run_segment_cards
    blocks = {}
    for i, d_ in enumerate(stu.dev_of): blocks.setdefault(str(d_), []).append(i)
    log(f"qad348 --split-cards {N}: " + ", ".join(f"layers {v[0]}-{v[-1]} on {k} ({torch.cuda.memory_allocated(k) / 2**30:.2f} GiB)" for k, v in blocks.items())
        + f"; head on {stu.devs[-1]}")
    return stu


class Trainer(qad345.Trainer):
    def spike_replay(self, upto):
        """the spike rule's EMA / counts / skip count of the steps before `upto` from OUT/spike.jsonl (the last record a step)"""
        p = self.spike_path
        if not os.path.exists(p): return
        last = {}
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r["step"] < upto: last[r["step"]] = r
        for s in sorted(last):
            r = last[s]
            if r["skip"]: self.n_spike += 1; continue
            for t, v in r["by"].items():
                e = self.spike_ema.get(t); self.spike_ema[t] = v["kl"] if e is None else 0.9 * e + 0.1 * v["kl"]; self.spike_n[t] = self.spike_n.get(t, 0) + 1
        self.log(f"qad348 spike replay: {len(last)} steps before step {upto} from {p}: skips {self.n_spike}, EMA {json.dumps(self.spike_ema)}, counts {json.dumps(self.spike_n)}")

    def run_group(self, ss, lr):
        if not getattr(self, "_replayed", False):
            self._replayed = True
            if self.a.spike_skip: self.spike_replay(int(ss[-1]) + 1)
        out = super().run_group(ss, lr)
        rec = {"step": int(ss[-1]) + 1, "time": time.strftime("%F %T")}
        for d_ in dict.fromkeys(self.stu.devs):
            ms = torch.cuda.memory_stats(d_)
            rec[str(d_)] = {"alloc_peak": round(torch.cuda.max_memory_allocated(d_) / 2**30, 3), "res_peak": round(ms.get("reserved_bytes.all.peak", 0) / 2**30, 3),
                            "free": round(torch.cuda.mem_get_info(d_)[0] / 2**30, 3)}
        with open(os.path.join(self.a.out, "mem348.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        return out


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--split-cards", type=int, default=0, help="w348: the naive split over N >= 2 cards by qad348's own loop (with --split-layers K > 0); 0 = qad345's two-card split (qad220's loop)")
    return ap


Q.Trainer, Q.parser, Q.build_student = Trainer, parser, build_student

if __name__ == "__main__":
    Q.main()
