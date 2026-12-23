#!/usr/bin/env python3
"""ftr507.py CFG.json OUTDIR (box2, one card) -- w507 (INDEX #492): train the 27B LM head on stored final states of the quantized trunk.
Loss "exact" (default when the rows carry the teacher's states): KL(softmax(W_bf16 t) || softmax(W x)) over the full vocabulary, t = the bf16
teacher's final state, x = the student's; the same number w476 / w499 report.  Loss "top512": the golden's top-512 + one tail bucket
(qad.chunk_kl; ~1.7 % under exact, diag507.py), only for rows without teacher states.  Every row weighs the same.  W [V, D] f32 master on the
card; the gradient stops at the head's input.  Logits bf16 x bf16 -> f32.  One pass over the rows in a fixed seeded order (same in every arm),
unless `epochs` > 1 (overfit test only).
Curves -> OUTDIR/curve.jsonl (one line every `eval_rows`, flushed; curve-set KL always by the exact loss when the curve set has teacher states),
OUTDIR/steps.jsonl (one line a step), OUTDIR/docs.npz (curve-set KL per document at step 0 / best / last), OUTDIR/summary.json last.
CFG keys (defaults in DEF): train, curve (data507 specs), rows, batch, opt (adam | psgd), lr, sched (const | cos | lin | range), lr_lo / lr_hi
(range test), warm_rows, shrink (pseudo-rows of a Gaussian prior around W0, curvature = mean input second moment; 0 = none), avg_half (EMA
half-life of the averaged weights, rows), init / w0 (bf16 | shipped | w499:NAME | w476:NAME | bf16gain:SD), psgd_damp, psgd_mom, adam_b1 / b2 /
eps, div (stop when the smoothed train KL exceeds div x its first value), ckpt, eval_train (also judge the training rows), eval_bs,
param (full | gainbias: only per-token log-gain + bias over the w0 head, Adam, shrink = L2 on them in pseudo-rows), ckpt_if_better (save
the end weights whose typical-document interval on the full curve set lies below 1), curve_sub_rows (> 0: the points between start and end read a fixed seeded subset of whole curve documents of about that many rows, keys
curve_raw / curve_avg; the full curve set is read at step 0 and at the end, keys curve_full_raw / curve_full_avg; best = on the subset)."""
import json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from data507 import V, D, load

torch.set_grad_enabled(False)
dev = torch.device("cuda:0"); BF = torch.bfloat16; F32 = torch.float32; CH = 31040   # 8 vocabulary chunks
CK = "/data/q27/models/qwen38-27b-bf16"; W476 = "/hero/q27/w476"; W499 = "/hero/q27/w499"
DEF = dict(rows=300_000, batch=1024, opt="adam", lr=1e-4, sched="const", lr_lo=None, lr_hi=None, warm_rows=10_000, shrink=0.0, avg_half=30_000,
           init="bf16", w0="bf16", psgd_damp=0.01, psgd_mom=0.9, adam_b1=0.9, adam_b2=0.99, adam_eps=1e-8, div=3.0, eval_rows=20_000, seed=507,
           ckpt=False, ckpt_if_better=True, param="full", eval_train=False, epochs=1, curve="w476:judge:250", train="w476:fit:250", limit_s=3000, eval_bs=2048, curve_sub_rows=0)
WT = None                                                                            # the teacher's head (bf16, original), set by main / users


def mm(a, b):
    """a @ b with f32 accumulation and output (the card's bf16 GEMM; the CPU path is only for dry507.py)"""
    return torch.mm(a, b, out_dtype=F32) if a.is_cuda else torch.mm(a.float(), b.float())


def bf16_head():
    from safetensors import safe_open
    f = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
    with safe_open(f"{CK}/{f}", "pt") as h: return h.get_tensor("lm_head.weight").to(dev)


def head(spec):
    """-> W f32 [V, D] on the card: bf16 head, the shipped 2.50 head, a decoded encode of w499 / w476 (scales applied, f16 rounded as the
    scorer), or bf16gain:SD = the bf16 head with every row scaled by exp(SD N(0, 1)) (seed 0; a synthetic damage)"""
    if spec == "bf16": return bf16_head().float()
    if spec.startswith("bf16gain:"):
        g = torch.Generator(device=dev).manual_seed(0); return bf16_head().float().mul_(torch.randn(V, 1, device=dev, generator=g).mul_(float(spec.split(":")[1])).exp_())
    sys.path.insert(0, f"{W476}/code"); import headlab as L
    if spec == "shipped": Q, su, sv, _ = L.load_level(f"{L.LV['250']}/head", f"{L.LV['250']}/R16.npy")
    else:
        src, name = spec.split(":"); L.R = W499 if src == "w499" else W476
        try: Q, su, sv, _ = L.load_enc(name)
        finally: L.R = W476
    return Q.mul_(su).mul_(sv[:, None]).half().float()


def _bf(w): return w if w.dtype in (BF, torch.float16) else w.to(BF)


def logits(x, W):
    z = torch.empty(len(x), V, device=dev); xw = x.to(W.dtype if W.dtype in (BF, torch.float16) else BF)
    for c in range(0, V, CH): w = W[c:c + CH]; z[:, c:c + CH] = mm(xw, (w if w.dtype in (BF, torch.float16) else w.to(BF)).T)
    return z


def kl_grad_top(x, W, tid, tlp, pt, grad):
    """the golden's lumped form.  x [B, D] bf16; W [V, D].  -> (KL per row [B] f32, g = dKL_mean/dz [B, V] bf16 or None)"""
    B = len(x); z = logits(x, W)
    zt = z.gather(1, tid); lse = torch.logsumexp(z, -1); z.scatter_(1, tid, float("-inf")); lst = torch.logsumexp(z, -1)
    lqh = zt - lse[:, None]; lqt = lst - lse; p = tlp.exp(); ptc = pt.clamp_min(0); S = p.sum(1) + ptc
    A = (p * (lqh.neg().add_(tlp))).sum(1) + torch.where(ptc > 0, ptc * (torch.log(ptc.clamp_min(1e-30)) - lqt), torch.zeros_like(ptc))
    kl = A / S - torch.log(S)
    if not grad: del z; return kl, None
    g = torch.empty(B, V, dtype=BF, device=dev); wt = (ptc / S)[:, None]               # dKL/dz = q - p~; p~ = p / S on the top ids, (pt / S) q_j / q_tail elsewhere
    for c in range(0, V, CH):
        zc = z[:, c:c + CH]; g[:, c:c + CH] = ((zc - lse[:, None]).exp_() - wt * (zc - lst[:, None]).exp_()).div_(B)
    del z; g.scatter_(1, tid, ((lqh.exp() - p / S[:, None]) / B).to(BF))
    return kl, g


def kl_grad_exact(x, xt, W, grad):
    """exact KL to the teacher softmax(WT xt).  -> (KL per row [B] f32, g = dKL_mean/dz = (q - p) / B [B, V] bf16 or None)"""
    B = len(x); z = logits(x, W); zt = logits(xt, WT); ls = torch.logsumexp(z, -1)[:, None]; lt = torch.logsumexp(zt, -1)[:, None]
    kl = torch.zeros(B, dtype=torch.float64, device=dev); g = torch.empty(B, V, dtype=BF, device=dev) if grad else None
    for c in range(0, V, CH):
        a = zt[:, c:c + CH].sub_(lt); s = z[:, c:c + CH].sub_(ls); p = a.exp()
        kl += (p * (a - s)).sum(1, dtype=torch.float64)
        if grad: g[:, c:c + CH] = s.exp_().sub_(p).div_(B)
    del z, zt; return kl.float(), g


def kl_grad_gb(x, xt, W0, gam, bias):
    """per-token gain + bias head z = exp(gam) * (W0 x) + bias, exact KL.  -> (KL per row [B] f32, dKL_mean/dgam [V], dKL_mean/dbias [V])"""
    B = len(x); z0 = logits(x, W0); gn = gam.exp(); z = z0 * gn + bias; zt = logits(xt, WT); ls = torch.logsumexp(z, -1)[:, None]; lt = torch.logsumexp(zt, -1)[:, None]
    kl = torch.zeros(B, dtype=torch.float64, device=dev); dg = torch.empty(V, device=dev); db = torch.empty(V, device=dev)
    for c in range(0, V, CH):
        a = zt[:, c:c + CH].sub_(lt); s = z[:, c:c + CH] - ls; p = a.exp(); kl += (p * (a - s)).sum(1, dtype=torch.float64)
        gz = s.exp_().sub_(p).div_(B); db[c:c + CH] = gz.sum(0); dg[c:c + CH] = (gz * z0[:, c:c + CH]).sum(0) * gn[c:c + CH]
    del z, z0, zt; return kl.float(), dg, db


def kl_grad(rs_batch, W, grad):
    x, tid, tlp, pt, xt = rs_batch
    return kl_grad_exact(x, xt, W, grad) if xt is not None else kl_grad_top(x, W, tid, tlp, pt, grad)


def _chunk(h, c):
    """vocabulary chunk c of a head spec: W [V, D] or (W0, gain [V] or None, bias [V] or None) -> (bf16 / f16 weights, bias chunk or None)"""
    if isinstance(h, tuple):
        W, g, b = h; w = W[c:c + CH] if g is None else (W[c:c + CH].float() * g[c:c + CH, None]).to(BF); return _bf(w), None if b is None else b[c:c + CH]
    return _bf(h[c:c + CH]), None


def eval_heads(Ws, rs, bs=2048, top1=False):
    """KL per row of rowset rs under each head of Ws (W, or (W0, gain, bias)) -> list of numpy f32 (top1: also a list of per-row top-1
    agreement with the teacher, bool).  Exact when rs has teacher states: vocabulary chunks outside, row batches inside, online
    log-sum-exp (the teacher's logits are made once for all heads, no full-size conversion of a head)."""
    N = len(rs)
    if rs.T is None:
        assert not top1 and not any(isinstance(W, tuple) for W in Ws)
        out = []
        for W in Ws:
            Wb = _bf(W); k = np.empty(N, np.float32)
            for i in range(0, N, bs): b = rs.batch(np.arange(i, min(N, i + bs)), dev); k[i:i + bs] = kl_grad_top(b[0], Wb, b[1], b[2], b[3], False)[0].float().cpu().numpy()
            del Wb; out.append(k)
        return out
    f64 = dict(dtype=torch.float64, device=dev); mt = torch.full((N,), -math.inf, **f64); Zt = torch.zeros(N, **f64); ta = torch.zeros(N, dtype=torch.long, device=dev)
    ms = [torch.full((N,), -math.inf, **f64) for _ in Ws]; Zs = [torch.zeros(N, **f64) for _ in Ws]; Dd = [torch.zeros(N, **f64) for _ in Ws]; sa = [torch.zeros(N, dtype=torch.long, device=dev) for _ in Ws]
    for c in range(0, V, CH):
        wt = WT[c:c + CH]; wc = [_chunk(W, c) for W in Ws]
        for i in range(0, N, bs):
            j = slice(i, min(N, i + bs)); x, xt = rs.rows(j.start, j.stop, dev); zt = mm(xt, wt.T); mv, mi = zt.max(1); m = mv.double(); up = m > mt[j]; ta[j] = torch.where(up, mi + c, ta[j])
            m2 = torch.maximum(mt[j], m); sc = (mt[j] - m2).exp()
            e = (zt - m2.float()[:, None]).exp_(); Zt[j] = Zt[j] * sc + e.sum(1, dtype=torch.float64)
            for k, (w, bb) in enumerate(wc):
                zs = mm(x.to(w.dtype), w.T)
                if bb is not None: zs += bb
                Dd[k][j] = Dd[k][j] * sc + (e * (zt - zs)).sum(1, dtype=torch.float64)
                qv, qi = zs.max(1); q = qv.double(); sa[k][j] = torch.where(q > ms[k][j], qi + c, sa[k][j])
                q2 = torch.maximum(ms[k][j], q); Zs[k][j] = Zs[k][j] * (ms[k][j] - q2).exp() + (zs - q2.float()[:, None]).exp_().sum(1, dtype=torch.float64); ms[k][j] = q2
            mt[j] = m2
        del wc
    lt = mt + Zt.log(); kl = [(Dd[k] / Zt - lt + ms[k] + Zs[k].log()).float().cpu().numpy() for k in range(len(Ws))]
    return (kl, [(sa[k] == ta).cpu().numpy() for k in range(len(Ws))]) if top1 else kl


def eval_set(W, rs, bs=2048): return eval_heads([W], rs, bs)[0]


def summarize(k, rs):
    d = np.bincount(rs.doc, k.astype(np.float64), rs.ndoc); n = np.bincount(rs.doc, minlength=rs.ndoc); ty = np.array(rs.kinds); o = {"all": float(d.sum() / n.sum())}
    for t in sorted(set(rs.kinds)):
        m = ty == t
        if n[m].sum(): o[t] = float(d[m].sum() / n[m].sum())
    return o, d


def groups():
    F = torch.from_numpy(np.load(f"{W476}/out/fisher-qadgen.npy")).to(dev); rk = torch.empty(V, dtype=torch.long, device=dev); rk[F.argsort(descending=True)] = torch.arange(V, device=dev)
    return torch.where(rk < 1000, 0, torch.where(rk < 32768, 1, 2))      # frequent (top 1k by the qad pool's Fisher) / middle (to 32k) / rare


def main(cfg, out):
    global WT
    c = dict(DEF); c.update(cfg); os.makedirs(out, exist_ok=True); t0 = time.time(); json.dump(c, open(f"{out}/config.json", "w"), indent=1)
    tr = load(c["train"]); cv = load(c["curve"]).pin() if dev.type == "cuda" else load(c["curve"]); rng = np.random.default_rng(c["seed"])
    order = rng.permutation(len(tr)); N0 = min(c["rows"], len(tr)); order = order[:N0]; trs = tr.take(np.sort(order)) if c["eval_train"] else None
    if trs is not None and dev.type == "cuda": trs.pin()
    cvs = cv
    if c["curve_sub_rows"]:
        nd = np.bincount(cv.doc, minlength=cv.ndoc); pick = []; n = 0
        for k in np.random.default_rng(c["seed"] + 1).permutation(cv.ndoc):
            if n >= c["curve_sub_rows"]: break
            pick.append(k); n += nd[k]
        cvs = cv.take(np.nonzero(np.isin(cv.doc, pick))[0])
        if dev.type == "cuda": cvs.pin()
        print(f"curve subset: {len(pick)} of {cv.ndoc} documents, {len(cvs)} rows", flush=True)
    total = N0 * c["epochs"]; loss = "exact" if tr.T is not None else "top512"; closs = "exact" if cv.T is not None else "top512"
    print(f"train {tr.name} {N0} rows x {c['epochs']} ({loss}), curve {cv.name} {len(cv)} rows ({closs}), {time.time() - t0:.0f} s", flush=True)
    WT = bf16_head() if dev.type == "cuda" else head("bf16").to(BF)
    GB = c["param"] == "gainbias"
    if GB: W0 = WT if c["w0"] == "bf16" else head(c["w0"]).to(BF); W = torch.zeros(2, V, device=dev); assert c["opt"] == "adam"      # rows: log-gain, bias
    else: W = head(c["init"]); W0 = WT if c["w0"] == "bf16" else W.to(BF) if c["w0"] == c["init"] else head(c["w0"]).to(BF)
    spec = (lambda M: (W0, M[0].exp(), M[1])) if GB else (lambda M: M)
    grp = groups(); w0n = torch.zeros(3, dtype=torch.float64, device=dev)
    for a in range(0, V, CH): w0n += torch.bincount(grp[a:a + CH], W0[a:a + CH].float().square().sum(1).double(), 3)
    sub = torch.from_numpy(np.sort(rng.choice(len(tr), min(len(tr), 65536), replace=False)))
    Hm = torch.zeros(D, D, dtype=torch.float64, device=dev)
    for a in range(0, len(sub), 8192): x = tr.X[sub[a:a + 8192]].to(dev).double(); Hm += x.T @ x
    Hm /= len(sub); Hbar = float(Hm.diagonal().mean()); alpha = (1.0 if GB else Hbar) * c["shrink"] / N0
    P = torch.linalg.inv(Hm + c["psgd_damp"] * Hbar * torch.eye(D, dtype=torch.float64, device=dev)).float() if c["opt"] == "psgd" else None; del Hm
    m1 = torch.zeros_like(W); m2 = torch.zeros_like(W) if c["opt"] == "adam" else None
    E = W.clone(); bs = c["batch"]; be = 0.5 ** (bs / c["avg_half"])
    perrow = {}; cf = open(f"{out}/curve.jsonl", "w"); sf = open(f"{out}/steps.jsonl", "w"); docs = {}; best = [float("inf"), None, None]; tm = {"train": 0.0, "eval": 0.0}
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    def lr_at(r):
        if c["sched"] == "range": return c["lr_lo"] * (c["lr_hi"] / c["lr_lo"]) ** (r / total)
        w = min(1.0, (r + bs) / c["warm_rows"]) if c["warm_rows"] else 1.0; f = r / total
        return c["lr"] * w * {"const": 1.0, "cos": 0.5 * (1 + math.cos(math.pi * f)), "lin": 1 - f}[c["sched"]]

    def dist():
        if GB:                                                                   # rms log-gain per token group, largest |log-gain|; bias rms in the max slot's place below
            n = torch.bincount(grp, minlength=3).double(); return [float(v) for v in (torch.bincount(grp, W[0].double().square(), 3) / n).sqrt()], float(W[0].abs().max())
        d = torch.zeros(3, dtype=torch.float64, device=dev); mx = 0.0
        for a in range(0, V, CH):
            e = (W[a:a + CH] - W0[a:a + CH].float()).square().sum(1); d += torch.bincount(grp[a:a + CH], e.double(), 3)
            mx = max(mx, float((e / W0[a:a + CH].float().square().sum(1).clamp_min(1e-30)).max().sqrt()))
        return [float(v) for v in (d / w0n).sqrt()], mx

    def point(rows, info, full=False):
        sync(); te = time.time(); kr, ka = eval_heads([spec(W), spec(E)], cvs, c["eval_bs"]); sr, dr = summarize(kr, cvs); sa, da = summarize(ka, cvs); dg, mx = dist()
        L = dict(rows=rows, **info, curve_raw=sr, curve_avg=sa, curve_loss=closs, curve_rows=len(cvs), dist_freq_mid_rare=dg, max_row_change=mx)
        if GB: L["bias_rms"] = float(W[1].square().mean().sqrt())
        if full and cv.T is not None:                                           # full read with per-row KL and top-1 (rows.npz)
            (fr, fa), (t1r, t1a) = eval_heads([spec(W), spec(E)], cv, c["eval_bs"], top1=True); L["curve_full_raw"], fdr = summarize(fr, cv); L["curve_full_avg"], fda = summarize(fa, cv)
            L["top1_full_raw"], L["top1_full_avg"] = float(t1r.mean()), float(t1a.mean())
            if rows == 0: perrow.update(kl0=fr, t10=t1r)
            perrow.update(kl_raw=fr, kl_avg=fa, t1_raw=t1r, t1_avg=t1a)
        elif full and cvs is not cv:
            fr, fa = eval_heads([spec(W), spec(E)], cv, c["eval_bs"]); L["curve_full_raw"], fdr = summarize(fr, cv); L["curve_full_avg"], fda = summarize(fa, cv)
        else: fdr, fda = dr, da
        if full and cvs is cv and "curve_full_raw" not in L: L["curve_full_raw"], L["curve_full_avg"] = sr, sa
        if trs is not None: L["train_set_raw"] = summarize(eval_set(spec(W), trs, c["eval_bs"]), trs)[0]["all"]
        sync(); tm["eval"] += time.time() - te; L.update(s=round(time.time() - t0, 1), t_train=round(tm["train"], 1), t_eval=round(tm["eval"], 1))
        cf.write(json.dumps(L) + "\n"); cf.flush()
        print(f"rows {rows:8d} lr {info.get('lr', 0):.3g} train {info.get('train_kl', float('nan')):.5f} curve raw {sr['all']:.6f} avg {sa['all']:.6f} dist {dg[0]:.2e}/{dg[1]:.2e}/{dg[2]:.2e} "
              f"{L['s']} s (train {L['t_train']}, eval {L['t_eval']})" + (f" train-set {L['train_set_raw']:.5f}" if trs is not None else ""), flush=True)
        if rows == 0: docs["step0"] = fdr
        if full: docs["last_raw"], docs["last_avg"] = fdr, fda
        for k, s_, d, w in (("raw", sr, dr, W), ("avg", sa, da, E)):
            if s_["all"] < best[0]:
                best[:] = [s_["all"], k, rows]; docs["best_on_curve_points"] = d
                if c["ckpt"]: torch.save(w.to(BF).cpu(), f"{out}/best.pt.part"); os.replace(f"{out}/best.pt.part", f"{out}/best.pt")

    point(0, dict(lr=0.0), True); rows = 0; step = 0; acc = []; kl0 = None; sm = None; status = "done"; nan = 0; lastp = 0
    for ep in range(c["epochs"]):
        for a in range(0, N0 - bs + 1, bs):
            ts = time.time(); lr = lr_at(rows); b = tr.batch(order[a:a + bs], dev); x = b[0]
            if GB: kl, dgam, dbias = kl_grad_gb(x, b[4], W0, W[0], W[1]); g = None
            else: kl, g = kl_grad(b, W, True)
            k = float(kl.mean())
            if not math.isfinite(k): nan += 1; status = "nan"; print("NaN at rows", rows, flush=True); break
            kl0 = kl0 or k; sm = k if sm is None else 0.9 * sm + 0.1 * k
            gn = torch.zeros((), dtype=torch.float64, device=dev); sn = gn.clone(); step += 1; b1, b2 = c["adam_b1"], c["adam_b2"]
            if GB:
                G = torch.stack([dgam, dbias]); G.add_(W, alpha=alpha) if alpha else None; gn += G.square().sum(dtype=torch.float64)
                m1.mul_(b1).add_(G, alpha=1 - b1); m2.mul_(b2).addcmul_(G, G, value=1 - b2); u = (m1 / (1 - b1 ** step)).div_((m2 / (1 - b2 ** step)).sqrt_().add_(c["adam_eps"])).mul_(lr)
                sn += u.square().sum(dtype=torch.float64); W.sub_(u); E.lerp_(W, 1 - be); del G, u
            xp = None if GB else x if P is None else (x.float() @ P).to(BF)
            for v0 in (range(0) if GB else range(0, V, CH)):
                sl = slice(v0, v0 + CH); G = mm(g[:, sl].T, xp); w = W[sl]
                if c["opt"] == "adam":
                    if alpha: G.add_(w - W0[sl].float(), alpha=alpha)
                    gn += G.square().sum(dtype=torch.float64); m1[sl].mul_(b1).add_(G, alpha=1 - b1); m2[sl].mul_(b2).addcmul_(G, G, value=1 - b2)
                    u = (m1[sl] / (1 - b1 ** step)).div_((m2[sl] / (1 - b2 ** step)).sqrt_().add_(c["adam_eps"])).mul_(lr)
                else:
                    gn += G.square().sum(dtype=torch.float64); m1[sl].mul_(c["psgd_mom"]).add_(G); u = m1[sl] * lr
                    if alpha: u.add_(w - W0[sl].float(), alpha=lr * alpha / ((1 + c["psgd_damp"]) * Hbar))
                sn += u.square().sum(dtype=torch.float64); w.sub_(u); E[sl].lerp_(w, 1 - be); del G, u
            del b; g = None; rows += bs; acc.append(k)
            sf.write(json.dumps(dict(rows=rows, lr=lr, train_kl=k, gnorm=float(gn.sqrt()), step_norm=float(sn.sqrt()))) + "\n"); tm["train"] += time.time() - ts
            if sm > c["div"] * kl0: status = "diverged"; print(f"diverged at rows {rows}, lr {lr:.3g}, smoothed train KL {sm:.4f} > {c['div']} x {kl0:.4f}", flush=True); break
            if rows - lastp >= c["eval_rows"]:
                sf.flush(); point(rows, dict(lr=lr, train_kl=float(np.mean(acc)), gnorm=float(gn.sqrt()), step_norm=float(sn.sqrt()), nan=nan, clip=0, epoch=ep)); acc = []; lastp = rows
            if time.time() - t0 > c["limit_s"]: status = "time"; break
        if status != "done": break
    try: point(rows, dict(lr=lr_at(rows), train_kl=float(np.mean(acc)) if acc else float("nan"), nan=nan, clip=0, status=status, final=True), True)
    except Exception as e: print("final point failed:", e, flush=True)
    if c["ckpt"]: torch.save(W.to(BF).cpu(), f"{out}/last.pt.part"); os.replace(f"{out}/last.pt.part", f"{out}/last.pt")
    if perrow: np.savez(f"{out}/rows.npz", doc=cv.doc, **perrow)
    dec = {}                                                                     # RULE-s4: typical-document interval on the full curve set
    if "last_raw" in docs:
        ok = np.bincount(cv.doc, minlength=cv.ndoc) > 0; bi = np.random.default_rng(0).integers(0, ok.sum(), (300, ok.sum()))
        def hl(x): i, j = np.triu_indices(len(x)); return float(np.median((x[i] + x[j]) / 2))
        for w, M in (("raw", W), ("avg", E)):
            lr_ = np.log(docs[f"last_{w}"][ok] / docs["step0"][ok]); ci = np.exp(np.percentile([hl(lr_[r]) for r in bi], [2.5, 97.5])).tolist(); dec[w] = dict(hl=float(np.exp(hl(lr_))), hl_ci=ci, below=ci[1] < 1)
        cand = [w for w in dec if dec[w]["below"]] if c["ckpt_if_better"] else []
        keep = ["raw", "avg"] if GB else sorted(cand, key=lambda w: dec[w]["hl"])[:1]        # full head: only the better passing one (2.5 GB, /hero is tight)
        for w in keep:
            M = W if w == "raw" else E; torch.save((M if GB else M.to(BF)).cpu(), f"{out}/end-{w}.pt.part"); os.replace(f"{out}/end-{w}.pt.part", f"{out}/end-{w}.pt"); dec[w]["saved"] = True
    np.savez(f"{out}/docs.npz", rows_per_doc=np.bincount(cv.doc, minlength=cv.ndoc), kinds=np.array(cv.kinds), doc_ids=np.array(cv.doc_ids), **docs)
    S = dict(status=status, rows=rows, steps=step, best_on_curve_points=dict(kl=best[0], which=best[1], rows=best[2], rows_read=len(cvs)), kl_step0=float(docs["step0"].sum() / len(cv)),
             rule_s4=dec, final_full=dict(raw=float(docs["last_raw"].sum() / len(cv)), avg=float(docs["last_avg"].sum() / len(cv))), loss=loss, curve_loss=closs,
             alpha=alpha, Hbar=Hbar, t_train=round(tm["train"], 1), t_eval=round(tm["eval"], 1), s=round(time.time() - t0, 1))
    json.dump(S, open(f"{out}/summary.json.part", "w"), indent=1); os.replace(f"{out}/summary.json.part", f"{out}/summary.json"); print("FTR DONE", json.dumps(S), flush=True)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])), sys.argv[2])
