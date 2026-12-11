#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad343.py (w343, INDEX #331) = qad326.py (host-offload FTR: freed tensors' fp32 master / grad accumulator / Adam state in host memory) on qad220's w225
two-card split loop (--split-layers K: one process, the naive split = one autograd graph over both cards; buffered KV, --state-card-gb parking), the
finals trainer's long-document path. Additions:

  gradient window   = --Q. A stream trains Q positions of its documents a step; a Q-token segment is ONE autograd graph (attention over the carried prefix,
                      GDN chunk scan, every layer checkpointed), so gradients cross every 1,024-token boundary inside it; the state is carried DETACHED only
                      between Q-windows (qad220's SegCache / SegCacheBuf). Arms are labelled "window Q, detached between windows".
  --add-calib-docs FILE   a JSON list of calib document indices appended to the corpus items (each to --cap tokens, i.e. whole below the cap) after the
                      --pool filter: the qad-pool long tail on top of the legacy mix. The fixed-eval documents are chosen from --pool as before (unchanged
                      set) and must not be listed (asserted).
  --spike-skip X    (critic E6 / common-1210) an optimizer step is NOT applied when, for any corpus tag with >= 256 rows this step, the step's train KL
                      exceeds X x that tag's EMA (decay 0.9 over the tag's earlier applied steps with >= 256 rows; armed from the tag's 4th such step). The
                      skipped step's gradient (scales and the host accumulators) is discarded, the lr schedule moves on; OUT/spike.jsonl logs every step's
                      per-tag ratio and each skip. 0 = off.
  --seg-kl-cap      qad323's tail-safe segment cap is allowed in host mode (qad326 asserted it off).
  host offload      the segment gradients of freed tensors on either card go to the host (each card's stream synchronised, not just the current one).
  --eval-only sets with --split-layers K: qad323's per-document read on two cards (LD-A's 64k-256k docs; one card OOMs at ~39k tokens).

Without --free-key (or --free-offload none) this is qad326 / qad323 / qad220 unchanged. Supported in host mode: one process, no --pipeline / --pipe-procs,
the plain KL loss, --clip-doc > 0 (as qad326)."""
import contextlib, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "326-grid-ftr"))
import numpy as np
import torch
import qad326                     # noqa: E402  (patches qad323 -> qad220)
qad323 = qad326.qad323
Q = qad326.Q
BF = torch.bfloat16
ADD = [None]


class HostFreeCards(qad326.HostFree):
    """qad326.HostFree with the device-to-host / host-to-device copies synchronised on every card that holds a freed tensor (two-card split)"""
    def __init__(self, params, betas, eps, log):
        super().__init__(params, betas, eps, log)
        self.devs = list(dict.fromkeys(p.device for p in params))

    def sync(self):
        for d in self.devs: torch.cuda.current_stream(d).synchronize()

    def flush(self, f):
        if all(p.grad is None for p in self.p): return
        k = self.k; self.k ^= 1; t0 = time.time()
        if self.fut[k] is not None: self.fut[k].result()
        t1 = time.time(); self.t["flush_wait"] += t1 - t0
        bk = self.buf[k]; live = []
        for j, p in enumerate(self.p):
            if p.grad is None: continue
            bk[j].copy_(p.grad, non_blocking=True); live.append(j)
        self.sync()
        for p in self.p: p.grad = None
        self.t["flush_copy"] += time.time() - t1
        g0 = self.g0

        def add():
            for j in live:
                if g0 is not None: g0[j].add_(bk[j])
                self.acc[j].add_(bk[j], alpha=f)
        self.fut[k] = self.pool.submit(add)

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
            torch.cuda.current_stream(p.device).synchronize()        # buf[0] is reused by the next tensor
        for m, a in zip(self.m, self.acc): m.grad = None; a.zero_()
        self.t["upload"] += time.time() - t1

    def discard(self):
        """--spike-skip: drop the step's accumulated gradient (no Adam step, masters unchanged)"""
        self.wait()
        for a in self.acc: a.zero_()

    @torch.no_grad()
    def load(self, z):
        for m, v in zip(self.m, z["master"]): m.copy_(v)
        self.opt.load_state_dict(z["opt"])
        for st in self.opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.dim() > 0 and not v.is_pinned(): st[k] = v.pin_memory()
        for j, (p, m) in enumerate(zip(self.p, self.m)):
            self.buf[0][j].copy_(m); p.copy_(self.buf[0][j]); torch.cuda.current_stream(p.device).synchronize()


class Trainer(qad326.Trainer):
    def __init__(self, *args, **kw):
        qad323.Trainer.__init__(self, *args, **kw)                # qad326's __init__ minus its one-card / no-tail asserts (re-checked below)
        self.host = None
        a = self.a
        self.spike_ema, self.spike_n, self.n_spike = {}, {}, 0
        self.spike_path = os.path.join(a.out, "spike.jsonl")
        fls = getattr(self.stu, "free", [])
        if qad326.MODE[0] == "none" or not fls:
            assert not a.spike_skip, "--spike-skip: host mode only (--free-key + --free-offload host)"
            return
        assert self.d.world == 1 and not self.stage_mode and not getattr(a, "pipeline", False) and self.tap is None and self.loc is None, \
            "qad343 host mode: one process, the default or the w225 naive-split loop (no --pipeline / --pipe-procs / taps / local MSE)"
        assert not self.lo and not self.pin and self.fmask is None and a.prompt_weight == 0 and Q.HARD[0] == 0 and a.clip_doc > 0, \
            "qad343 host mode: no LoRA / mask / prompt weight / hard rows; --clip-doc > 0"
        ids = {id(fl.W) for fl in fls}
        g_free = [g for g in self.opt.param_groups if any(id(p) in ids for p in g["params"])]
        assert len(g_free) == 1 and all(id(p) in ids for p in g_free[0]["params"]), "the ':m' group must hold exactly the freed tensors"
        self.free_base = g_free[0]["base"]
        self.opt.param_groups.remove(g_free[0])
        self.fids = ids
        self.host = HostFreeCards([fl.W for fl in fls], (0.9, a.beta2), a.eps, self.log)
        self.keys = [fl.key for fl in fls]
        self.log(f"qad343: freed tensors on {sorted({str(fl.W.device) for fl in fls})}; loop {'w225 split / buffered KV' if self.w225 else 'default'}; "
                 f"gradient window Q {a.Q} (detached between windows); cap {a.cap}; spike skip {a.spike_skip or 'off'}; seg-kl-cap {a.seg_kl_cap or 'off'}")

    def spike_check(self, accs):
        """--spike-skip: True when the step must not be applied; logs every step's per-tag ratios to OUT/spike.jsonl"""
        X = self.a.spike_skip; rec = {"step": int(getattr(self, "_step_no", 0)), "by": {}}; skip = False
        cur = {}
        for t, k in self.tix.items():
            kl, n = float(accs[2 * k]), int(accs[2 * k + 1])
            if n >= 256: cur[t] = kl / n
        for t, v in cur.items():
            e = self.spike_ema.get(t); n = self.spike_n.get(t, 0)
            r = v / e if e else None
            rec["by"][t] = {"kl": v, "ema": e, "ratio": r, "armed": n >= 3}
            if X > 0 and n >= 3 and r is not None and r > X: skip = True
        if not skip:
            for t, v in cur.items():
                e = self.spike_ema.get(t); self.spike_ema[t] = v if e is None else 0.9 * e + 0.1 * v; self.spike_n[t] = self.spike_n.get(t, 0) + 1
        else: self.n_spike += 1
        rec["skip"] = skip; rec["n_skip"] = self.n_spike
        if self.d.rank == 0:
            with open(self.spike_path, "a") as f: f.write(json.dumps(rec) + "\n")
        if skip: self.log(f"SPIKE SKIP (step {rec['step']}): {json.dumps(rec['by'])}; skipped so far {self.n_spike}")
        return skip

    def run_group(self, ss, lr):
        """qad326's host-offload step on qad220's segment loops: the w225 naive split (state_in / state_out: KV buffers, parking) or the default loop"""
        if self.host is None: return super().run_group(ss, lr)
        if not self.w225 and not self.a.spike_skip: return super().run_group(ss, lr)     # qad326's default loop, unchanged
        assert self.w225, "--spike-skip in host mode: the w225 loop only (--split-layers / --state-card-gb)"
        a, stu, H = self.a, self.stu, self.host
        self._step_no = int(ss[-1]) + 1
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
        work = [(sid, it, sa, sb) for s_ in ss for sid in self.mine for (it, sa, sb) in self.steps[s_][sid]]
        for sid, it, sa, sb in work:                                # = qad220 run_segs_w225's naive-split loop + the host flush after each segment
            gi, i, n_doc = self.C.items[it][:3]
            snap = [None if p.grad is None else p.grad.detach().clone() for p in self.Ps]
            stu.kv_cap = n_doc + getattr(stu, "pos_off", 0)
            prev = self.state_in(sid, it, sa, acc)
            with Q.devctx(stu.devs[-1]), torch.set_grad_enabled(torch.is_grad_enabled() and not self.is_hist(it)):
                kl, m, nxt = Q.seg_loss(stu, self.C.g, (gi, i), sa, sb, prev)
                if m: (kl / N).backward()
            f = self.clip_seg_host(snap, m, N) if m else 1.0
            H.flush(f)
            t = self.tix[self.C.tags[gi]]; acc[2 * t] += float(kl); acc[2 * t + 1] += m
            self.state_out(sid, it, sb, n_doc, nxt)
            del prev, nxt, snap
        stu.kv_cap = 0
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
        accs = flat[nflat:]
        if a.spike_skip and self.spike_check(accs):
            H.discard(); self.opt.zero_grad(set_to_none=True); self.clip = None
            return accs, time.time() - t0
        if a.spike_skip == 0: self.spike_check(accs)             # logging only (never skips)
        self.clip = None; fc = 1.0
        if a.clip_gnorm > 0:
            fc, thr = Q.clip_factor(self.gn_hist, self.gnorm, a.clip_gnorm)
            self.gn_hist.append(self.gnorm)
            if fc < 1.0: flat[:nflat] *= fc; self.clip = (fc, thr)
        o = 0
        for p in self.Ps:
            n = p.numel(); p.grad = flat[o:o + n].view_as(p).to(p.device, torch.float32); o += n
        self.opt.step()
        H.step(lr * self.free_base / a.lr, fc)
        self.host_t = {k: round(v, 2) for k, v in H.t.items()}; self.log(f"host times (cumulative s): {json.dumps(self.host_t)}, step wall {time.time() - t0:.1f} s")
        with torch.no_grad():
            for p in self.scal: p.clamp_(-a.trust, a.trust)
        return accs, time.time() - t0


class CorpusPlus(Q.D.Corpus):
    """data181.Corpus + --add-calib-docs: the listed calib documents appended as items (to --cap tokens), whatever their pool"""
    def __init__(self, chunks, cap, calib=None, pools=None, pool="qad", min_rows=16, cache=None, genmask=None):
        super().__init__(chunks, cap, calib=calib, pools=pools, pool=pool, min_rows=min_rows, cache=cache, genmask=genmask)
        if not ADD[0]: return
        assert calib, "--add-calib-docs needs --calib"
        gc = len(self.g) - 1; have = {(g_, i_) for g_, i_, _, _ in self.items}
        for i in json.load(open(ADD[0])):
            i = int(i)
            assert (gc, i) not in have, f"--add-calib-docs: calib doc {i} is already an item"
            n = min(cap, self.g[gc].ntok(i)); nr = self.g[gc].nrows(i, cap)
            if nr >= min_rows: self.items.append((gc, i, n, nr))


@torch.no_grad()
def eval_sets_split(a, d, log):
    """w343: qad323's --eval-only --eval-sets on TWO cards (--split-layers K: the naive split, buffered KV) for documents one card cannot hold (LD: 64k-256k;
    one card OOMs already at ~39k tokens). Same per-document loop as qad323.eval_sets (segments of --Q tokens carrying the state, scored rows, OUT/eval-NAME.json);
    without --split-layers: qad323.eval_sets unchanged"""
    if not a.split_layers: return _orig_eval_sets(a, d, log)
    assert d.world == 1 and a.tie_groups <= 1 and not a.pipe_procs, "--eval-only --split-layers: one process, no ties"
    torch.cuda.set_device("cuda:1")
    stu = Q.build_student(a, ["cuda:0", "cuda:1"], lambda s_: log(s_, True))
    Q.apply196(a, stu, log); Q.ATTN_GQA[0] = a.attn_gqa; Q.apply_remap(a, stu, log); Q.use_seg_attention(stu)
    if a.compile_scales: Q.use_compiled_scales(stu, a.a8, a.a8_int8, a.dynamo_limit); log(f"QLinear scales compiled (a8 {a.a8}, int8 {a.a8_int8})")
    elif a.a8: Q.use_a8(stu, a.a8_int8)
    stu.split = a.split_layers; stu.kvbuf = True; stu.pos_off = 0; stu.kv_cap = 0
    if a.init:
        z = torch.load(a.init, weights_only=False)["state"]
        extra = sorted(set(z) - set(stu.P)); assert not extra, f"--init {a.init}: {len(extra)} parameters this student does not have, e.g. {extra[:3]}"
        stu.load_state(z); log(f"state from {a.init}: {len(z)} parameters; the student has {len(stu.P)}")
    log(f"qad343 split read: layers 0-{a.split_layers - 1} on cuda:0, the rest + head on cuda:1, attention gqa {a.attn_gqa}, segments of {a.Q}")
    for spec in a.eval_sets.split(","):
        name, _, rest = spec.partition("="); gdir, _, dj = rest.partition("@")
        fn = os.path.join(a.out, f"eval-{name}.json")
        if os.path.exists(fn): log(f"{name}: {fn} exists, skipped"); continue
        gold = Q.D.Gold(gdir); idx = json.load(open(dj)) if dj else list(range(len(gold.docs)))
        docs = []; t0 = time.time(); kt = 0.0; nt = 0
        for k, i in enumerate(idx):
            n = gold.ntok(i)
            if len(gold.scored(i, 0, n)[0]) == 0: docs.append({"i": i, "tokens": n, "rows": 0, "kl_sum": 0.0}); continue
            stu.kv_cap = n; prev, p, tot, rows = None, 0, 0.0, 0
            with Q.devctx(stu.devs[-1]):
                while p < n:
                    q = min(n, p + a.Q); kl, m, prev = Q.seg_loss(stu, [gold], (0, i), p, q, prev); tot += float(kl); rows += m; p = q
            del prev; stu.kv_cap = 0
            for d_ in ("cuda:0", "cuda:1"):                       # 12-11: a document's KV buffers (capacity = its length) fragment the cache for the next one
                with torch.cuda.device(d_): torch.cuda.empty_cache()   # (ld8-ctl8k OOMed on doc 6 where ld8-base passed); numerics unchanged
            docs.append({"i": i, "tokens": n, "rows": rows, "kl_sum": tot}); kt += tot; nt += rows
            log(f"{name}: doc {k + 1} / {len(idx)} ({n} tokens): running KL {kt / max(nt, 1):.6f} over {nt} rows, {time.time() - t0:.0f} s")
        rec = {"set": name, "golden": gdir, "docs_file": dj or None, "init": a.init, "free_key": a.free_key, "level": a.level, "a8": a.a8, "Q": a.Q, "split": a.split_layers,
               "rows": nt, "kl_row": kt / max(nt, 1), "wall_s": round(time.time() - t0, 1), "docs": docs}
        json.dump(rec, open(fn + ".part", "w")); os.replace(fn + ".part", fn)
        log(f"EVAL DONE {fn}: KL {rec['kl_row']:.6f} over {nt} gen rows, {len(docs)} documents, {rec['wall_s']} s")


_orig_eval_sets = qad323.eval_sets
qad323.eval_sets = eval_sets_split


_orig_build_data = Q.build_data


def build_data(a, d, log):
    ADD[0] = a.add_calib_docs
    if a.add_calib_docs:
        Q.D.Corpus = CorpusPlus
        add = [int(x) for x in json.load(open(a.add_calib_docs))]
        log(f"qad343 --add-calib-docs {a.add_calib_docs}: {len(add)} calib documents appended whole (to cap {a.cap})")
    out = _orig_build_data(a, d, log)
    if a.add_calib_docs and a.fixed_eval:
        fe = set(json.load(open(os.path.join(a.out, "fixed-eval-docs.json"))))
        assert not (fe & set(add)), f"--add-calib-docs: fixed-eval docs listed: {sorted(fe & set(add))}"
    return out


_orig_parser = Q.parser


def parser():
    ap = _orig_parser()
    ap.add_argument("--add-calib-docs", default=None, help="w343: JSON list of calib doc indices appended whole (to --cap) to the corpus items")
    ap.add_argument("--spike-skip", type=float, default=0.0, help="w343: skip an optimizer step whose per-corpus train KL > X x its EMA (0 = off; host mode)")
    return ap


Q.Trainer, Q.parser, Q.build_data = Trainer, parser, build_data

if __name__ == "__main__":
    Q.main()
