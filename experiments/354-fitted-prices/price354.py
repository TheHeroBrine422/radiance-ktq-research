#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""price354.py (w354, INDEX #342) = qad220 with its `--gradnoise` entry replaced (as grad308.py): ONE gradient pass over N plan steps at the level's own scales
(no optimizer step) that prices, for every trunk linear and every candidate weight W_c, the change of the in-trainer KL (student = the level, teacher = the bf16
golden) when the linear's effective weight W_s is replaced by W_c:

  per row r of a segment:  d_r = dy_r . (y_c(x_r) - y_s(x_r))     (dy_r = dL/dy at the linear's output, L = the segment's KL SUM; y_* = the linear's output with W_*)
  first order   P1 = sum_r d_r            (= <dL/dW, W_c - W_s>, A2's first-order price on these rows)
  second order  P2 = 1/2 sum_r d_r^2      (empirical Fisher / Gauss-Newton price of the move)
accumulated per knapsack UNIT (stacked units, e.g. ffn_gate_up = gate + up, sum their d_r per row before squaring) x candidate, per segment (document-tagged: the
bootstrap over documents). One extra GEMM chain per candidate in the backward; no f32 G accumulator. y_c is the QLinear forward with the candidate's own suh / svh /
codes (rxq.deq decode on the card), y_s the same arithmetic with the level's codes, both in f32 from the same input x (the saved QLinear input).

Candidates (--cand NAME=DIR[:R0], DIR = a trainer-format level (trellis / suh / svh) or 'bf16' = the checkpoint's weight). Each candidate's decode + GEMMs cost
the same per SEGMENT whatever its rows (the 12-12 smoke: ~13 s per candidate set per segment, 9 segments a step on short documents), so a segment gets candidate c's
GEMMs with probability p = min(1, rows / R0_c) and its sums enter with weight 1 / p (unbiased; prices = weighted sums / weighted rows). R0 default 4096; the disk-streamed
candidates use a larger R0. A candidate whose code is identical to the level's at a key (same K, same trellis bytes) is skipped there (d = 0).
Window / context: whatever the qad220 flags say (w354: --split-layers 32 --attn-gqa --Q 8192 --V 1 --cap 262144: whole documents up to 256k, gradient window 8,192
tokens, state detached between windows).

  price354.py OUT (qad220's arguments) --gradnoise N --cand 2.50m=DIR --cand bf16=bf16:3 ... --units MAP214.json
Outputs OUT/price354.npz (seg_* per-segment arrays; units, cands) + OUT/price354.json (summary, per unit x cand totals, K's), written .part then renamed;
OUT/price354-partial.npz every 10 steps (restart = rerun: finished steps are NOT resumed; the pass is one job)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "..", "tools", "qad", "qad220"),):
    if os.path.exists(os.path.join(p, "qad220.py")): sys.path.insert(0, p); break
import numpy as np
import torch

try:
    import qad220 as Q
    qmodel = Q.qmodel
except Exception:
    Q = None
BF = torch.bfloat16
_OUT_F32 = [None]


def read_t(path, name):
    """one tensor from a safetensors file, the file mapped only for this read (no handle kept: the process does not hold the file's pages)"""
    from safetensors import safe_open
    with safe_open(path, "pt", device="cpu") as f: return f.get_tensor(name)


def lv_raw(lv, key):
    return {t: read_t(os.path.join(lv.d, lv.ix[f"{key}.{t}"]), f"{key}.{t}") for t in ("trellis", "suh", "svh")}


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) / 2**20
    return 1e9


def mm_f32(a, b):
    """a @ b (bf16 inputs) with an f32 result: torch.mm(out_dtype=f32) where the backend has it, else the bf16 product cast"""
    if _OUT_F32[0] is not False:
        try:
            r = torch.mm(a, b, out_dtype=torch.float32); _OUT_F32[0] = True; return r
        except (TypeError, NotImplementedError, RuntimeError): _OUT_F32[0] = False
    return torch.mm(a, b).float()


class Cands:
    """the candidate weights of every trunk key: trainer-format levels (trellis on the host, decoded on the card per use) and / or 'bf16'"""
    def __init__(self, specs, model_dir, log):
        from rxq import deq
        self.deq = deq; self.c = []; self.model_dir = model_dir
        idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]; self.widx = idx
        for s in specs:
            name, rest = s.split("=", 1); d, r0 = (rest.rsplit(":", 1) + ["4096"])[:2] if ":" in rest else (rest, "4096")
            lv = None if d == "bf16" else deq.Level(d, "cpu")
            self.c.append({"name": name, "dir": d, "r0": float(r0), "lv": lv,
                           "table": {}, "keys": set(lv.keys()) if lv else None})
            log(f"candidate {name}: {d}, segment sampling p = min(1, rows / {r0})")

    def weight_c(self, ci, key, dev):
        """(kind, tensors) for candidate ci at key on dev: ('q', m bf16 [k, n], s, suh, svh, K) or ('w', W bf16 [n, k]) or None (not available)"""
        c = self.c[ci]
        if c["lv"] is None:
            f = self.widx.get(key + ".weight")
            if f is None: return None
            return ("w", read_t(os.path.join(self.model_dir, f), key + ".weight").to(dev, BF))
        if key not in c["keys"]: return None
        raw = lv_raw(c["lv"], key)
        if dev not in c["table"]: c["table"][dev] = c["lv"].table.to(dev)
        tr = raw["trellis"].to(dev); K = tr.shape[2] / 16
        w = self.deq.decode_hat(tr, K, c["table"][dev], chunk=1 << 14); del tr
        s = qmodel.int_form(c["lv"].codebook)
        if s is not None: m = torch.round(w / s).to(BF)
        else: m, s = w.to(BF), 1.0
        del w
        return ("q", m, s, raw["suh"].to(dev).float(), raw["svh"].to(dev).float(), K)

    def same_code(self, ci, key, lvl):
        c = self.c[ci]
        if c["lv"] is None or key not in c["keys"]: return False
        if tshape(c["lv"], key + ".trellis") != tshape(lvl, key + ".trellis"): return False
        a, b = lv_raw(c["lv"], key), lv_raw(lvl, key)
        return a["trellis"].shape == b["trellis"].shape and all(torch.equal(a[t], b[t]) for t in ("trellis", "suh", "svh"))


def tshape(lv, name):
    """a tensor's shape from a deq.Level's safetensors header (no read)"""
    from safetensors import safe_open
    with safe_open(os.path.join(lv.d, lv.ix[name]), "pt", device="cpu") as f: return tuple(f.get_slice(name).get_shape())


class S:
    cands = None; cur_rows = 0; active = []; seg_on = []; seg_w = {}; rng = None; oom = set(); n_oom = 0; skip = {}; unit_of = {}; units = []; seg = None; pend = {}; segs = []; NS = [1.0]; mod_key = {}


def y_lin(x0, suh, svh, mbf, s, H, k, n):
    """the QLinear forward in f32 out of the same bf16 GEMMs: ((x suh) H_k) @ m, then H_n (f32) * svh * s"""
    xr = (x0.float() * suh).to(BF)
    xr = (xr.view(-1, 128) @ H.to(BF)).view(-1, k)
    y = mm_f32(xr, mbf)
    y = (y.view(-1, 128) @ H).view(-1, n)
    return y * (svh * s)


class Tap(torch.autograd.Function):
    """identity on y; its backward sees dL/dy and prices the candidates of the linear on the saved input x0 (saved through the layer checkpoint: recomputed)"""
    @staticmethod
    def forward(ctx, y, x0, mod):
        ctx.save_for_backward(x0); ctx.mod = mod
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy):
        if not S.seg_on: return dy, None, None
        (x0,) = ctx.saved_tensors; mod = ctx.mod; key = mod.key
        with torch.no_grad():
            x0 = x0.reshape(-1, mod.k); g = dy.reshape(-1, mod.n).float() * S.NS[0]
            dev = x0.device; H = mod.H.to(dev) if mod.H.device != dev else mod.H
            wq = mod.wq if mod.wq.is_cuda else mod.wq.to(dev)
            ys = y_lin(x0, mod.su().float(), mod.sv().float(), qmodel.i8_to_bf16(wq), mod.s, H, mod.k, mod.n)
            for ci in S.seg_on:
                if (ci, key) in S.skip or ci in S.oom: continue
                try:
                    wc = S.cands.weight_c(ci, key, dev)
                    if wc is None: continue
                    if wc[0] == "w": yc = mm_f32(x0.to(BF), wc[1].t())
                    else: yc = y_lin(x0, wc[3], wc[4], wc[1], wc[2], H, mod.k, mod.n)
                    d = (g * (yc - ys)).sum(-1)
                except torch.OutOfMemoryError:                   # 12-12: the 3.00 pass died at step 40 on an OOM here: this candidate is dropped for this segment
                    S.oom.add(ci); wc = yc = d = None; torch.cuda.empty_cache(); continue
                u = S.unit_of[key]; kk = (u, ci)
                S.pend[kk] = d if kk not in S.pend else S.pend[kk] + d
                del wc, yc, d
            del ys
        return dy, None, None


def flush():
    """the finished segment's per-unit sums (first order sum d, second order 1/2 sum d^2) into S.segs"""
    if S.seg is None: return
    if S.pend:
        nu, nc = len(S.units), len(S.cands.c)
        s1 = np.zeros((nu, nc), np.float64); s2 = np.zeros((nu, nc), np.float64); hit = np.zeros((nu, nc), bool)
        wr = np.zeros(nc)
        for (u, ci), d in S.pend.items():
            if ci in S.oom: continue                             # a candidate that hit an OOM in this segment: none of its units count for the segment
            w = S.seg_w[ci]; d = d.double(); s1[u, ci] = w * float(d.sum()); s2[u, ci] = w * 0.5 * float((d * d).sum()); hit[u, ci] = True; wr[ci] = w * S.cur_rows
        S.segs.append({"doc": S.seg, "s1": s1, "s2": s2, "hit": hit, "rows": S.cur_rows, "wrows": wr})
    if S.oom: S.n_oom += len(S.oom)
    S.pend = {}; S.seg = None; S.seg_on = []; S.seg_w = {}; S.oom = set()


def fwd354(self, x):
    y = _ORIG_FWD(self, x)
    if getattr(self, "p354", False) and torch.is_grad_enabled() and y.requires_grad:
        y = Tap.apply(y, x, self)
    return y


def save(a, rec, final):
    nu, nc = len(S.units), len(S.cands.c)
    docs = np.array([f"{d[0]}:{d[1]}:{d[2]}:{d[3]}" for d in (s["doc"] for s in S.segs)], dtype=object).astype(str)
    z = {"units": np.array(S.units), "cands": np.array([c["name"] for c in S.cands.c]), "seg_doc": docs,
         "seg_s1": np.stack([s["s1"] for s in S.segs]) if S.segs else np.zeros((0, nu, nc)),
         "seg_s2": np.stack([s["s2"] for s in S.segs]) if S.segs else np.zeros((0, nu, nc)),
         "seg_hit": np.stack([s["hit"] for s in S.segs]) if S.segs else np.zeros((0, nu, nc), bool),
         "seg_step": np.array([s.get("step", -1) for s in S.segs]), "seg_rows": np.array([s.get("rows", 0) for s in S.segs]),
         "seg_wrows": np.stack([s["wrows"] for s in S.segs]) if S.segs else np.zeros((0, nc)), "nseg_all": np.array(S.nseg_all)}
    nm = "price354.npz" if final else "price354-partial.npz"
    np.savez(os.path.join(a.out, nm + ".part.npz"), **z); os.replace(os.path.join(a.out, nm + ".part.npz"), os.path.join(a.out, nm))
    if final:
        js = {"steps": rec, "rows": sum(r["rows"] for r in rec), "kl_row": sum(r["kl_row"] * r["rows"] for r in rec) / max(1, sum(r["rows"] for r in rec)),
              "cands": [{k: c[k] for k in ("name", "dir", "r0")} for c in S.cands.c], "segments_all": S.nseg_all, "oom_dropped": S.n_oom, "skipped_same_code": sorted(f"{S.cands.c[ci]['name']}|{k}" for ci, k in S.skip),
              "args": sys.argv[1:], "level": a.level}
        json.dump(js, open(os.path.join(a.out, "price354.json.part"), "w")); os.replace(os.path.join(a.out, "price354.json.part"), os.path.join(a.out, "price354.json"))


def gradprice(a, T, d, log):
    from rxq import deq
    stu = T.stu
    T.opt.step = lambda *x, **k: None
    m214 = json.load(open(a.units))["weights"]
    S.units = sorted(m214)
    for ui, u in enumerate(S.units):
        for k in m214[u]["keys"]: S.unit_of[k] = ui
    trunk = {k: q for k, q in stu.qlin.items() if ".layers." in k}
    miss = [k for k in trunk if k not in S.unit_of]; assert not miss, f"keys outside the unit map: {miss[:3]}"
    for q in trunk.values(): q.p354 = True
    S.cands = Cands(a.cand, a.model, log)
    lvl = deq.Level(a.level, "cpu")
    log(f"host memory after the student build: {Q.host_mem()}, MemAvailable {mem_avail_gb():.1f} GB")
    for ci in range(len(S.cands.c)):
        for k in trunk:
            if S.cands.same_code(ci, k, lvl): S.skip[(ci, k)] = True
    log(f"price354: {len(trunk)} trunk linears in {len(S.units)} units, {len(S.cands.c)} candidates, {len(S.skip)} (cand, key) pairs with the level's own code skipped")
    orig_seg_loss = Q.seg_loss

    def seg_loss354(stu_, g, doc, sa, sb, prev, *x, **k):
        flush(); S.seg = (int(doc[0]), int(doc[1]), int(sa), int(sb))
        out = orig_seg_loss(stu_, g, doc, sa, sb, prev, *x, **k)
        S.cur_rows = int(out[1]); S.nseg_all += 1
        # importance sampling of the segments that get the candidate GEMMs (unbiased: weight 1 / p): p = min(1, rows / r0) per candidate
        S.seg_on = []; S.seg_w = {}
        if S.cur_rows > 0 and torch.is_grad_enabled():
            for ci in S.active:
                p_ = min(1.0, S.cur_rows / S.cands.c[ci]["r0"])
                if S.rng.random() < p_: S.seg_on.append(ci); S.seg_w[ci] = 1.0 / p_
        return out
    Q.seg_loss = seg_loss354
    rec = []; t0 = time.time(); S.rng = np.random.default_rng(354); S.nseg_all = 0
    for s in range(a.gradnoise):
        st = a.gradnoise_from + s
        S.active = list(range(len(S.cands.c)))
        ma = mem_avail_gb()
        if ma < a.mem_floor:                                     # host RAM guard: the disk-streamed candidates (bf16 / other levels: r0 > 4096) wait for a later step
            S.active = [ci for ci in S.active if S.cands.c[ci]["r0"] <= 4096]; log(f"MemAvailable {ma:.1f} GB < {a.mem_floor}: streamed candidates skipped this step")
        S.NS[0] = float(T.step_rows(st))                         # the trainer backpropagates KL / N (N = the step's gen rows): d in KL-sum units
        n0 = len(S.segs)
        accs, w = T.run_group([st], 0.0)
        flush()
        for z in S.segs[n0:]: z["step"] = st
        kl = sum(float(accs[2 * k]) for k in range(len(T.tags))); rows = sum(float(accs[2 * k + 1]) for k in range(len(T.tags)))
        rec.append({"step": st, "rows": rows, "kl_row": kl / max(rows, 1), "wall": round(w, 1), "segs_priced": len(S.segs) - n0,
                    "evals": {S.cands.c[ci]["name"]: int(sum(z["hit"][:, ci].any() for z in S.segs[n0:])) for ci in range(len(S.cands.c))}})
        rec[-1]["host"] = Q.host_mem(); rec[-1]["mem_avail_gb"] = round(mem_avail_gb(), 1)
        log(json.dumps(rec[-1]) + f" peak {max(torch.cuda.max_memory_allocated(dv) for dv in stu.devs) / 2**30:.2f} GiB")
        if s % 10 == 9: save(a, rec, False)
    save(a, rec, True)
    log(f"price354 done: {a.gradnoise} steps, {sum(r['rows'] for r in rec):.0f} rows, {time.time() - t0:.0f} s")
    open(os.path.join(a.out, "price354.done"), "w").close()


def _extra(ap_fn):
    def wrapped():
        ap = ap_fn()
        ap.add_argument("--cand", action="append", default=[], help="w354: NAME=LEVELDIR[:EVERY] or NAME=bf16[:EVERY]")
        ap.add_argument("--units", required=False, default=None, help="w354: map214.json of the level (knapsack units -> keys)")
        ap.add_argument("--mem-floor", type=float, default=35.0, help="w354: below this MemAvailable (GB) a step skips the disk-streamed candidates")
        return ap
    return wrapped


if __name__ == "__main__":
    assert Q is not None
    _ORIG_FWD = qmodel.QLinear.forward
    qmodel.QLinear.forward = fwd354
    Q.gradnoise = gradprice
    for name in ("build_parser", "parser", "make_parser"):
        if hasattr(Q, name): setattr(Q, name, _extra(getattr(Q, name))); break
    else: raise SystemExit("qad220 has no parser factory to extend")
    Q.main()
