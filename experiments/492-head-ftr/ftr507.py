#!/usr/bin/env python3
"""ftr507.py CFG.json OUTDIR (box2, one card) -- w507 (INDEX #492): train the 27B LM head on stored final states of the quantized trunk.
Loss: the scorer's KL (qad.chunk_kl: teacher top-512 log-probs + tail mass, renormalized) of softmax(W x) to the bf16 teacher; every row
weighs the same.  W [V, D] f32 master on the card; the gradient stops at the head's input (states are fixed).  Logits in bf16 x bf16 -> f32,
as the scorer.  One pass over the rows in a fixed seeded order (same in every arm), unless `epochs` > 1 (overfit test only).
Curves -> OUTDIR/curve.jsonl (one line every `eval_rows`, flushed), OUTDIR/steps.jsonl (one line a step), OUTDIR/docs.npz (curve-set KL
per document at step 0 / best / last), OUTDIR/summary.json last (written .part, renamed).

CFG keys (defaults in DEF): train, curve (data507 specs), rows, batch, opt (adam | psgd), lr, sched (const | cos | lin | range),
lr_lo / lr_hi (range test), warm_rows, shrink (pseudo-rows n_half of a Gaussian prior around W0; 0 = none), avg_half (EMA half-life of the
averaged weights in rows), init / w0 (bf16 | shipped | w499:NAME | w476:NAME), psgd_damp, psgd_mom, adam_b1 / b2 / eps, div (stop when the
smoothed train KL exceeds div x its first value), ckpt (save best / last weights), eval_train (also judge the training rows themselves)."""
import json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from data507 import V, D, load

torch.set_grad_enabled(False)
dev = torch.device("cuda:0"); BF = torch.bfloat16; F32 = torch.float32; CH = 31040   # 8 vocabulary chunks
CK = "/data/q27/models/qwen38-27b-bf16"; W476 = "/hero/q27/w476"; W499 = "/hero/q27/w499"
DEF = dict(rows=300_000, batch=1024, opt="adam", lr=1e-4, sched="const", lr_lo=None, lr_hi=None, warm_rows=10_000, shrink=0.0, avg_half=30_000,
           init="bf16", w0="bf16", psgd_damp=0.01, psgd_mom=0.9, adam_b1=0.9, adam_b2=0.99, adam_eps=1e-8, div=3.0, eval_rows=20_000, seed=507,
           ckpt=False, eval_train=False, epochs=1, curve="w476:judge:250", train="w476:fit:250", limit_s=3000)


def mm(a, b):
    """a @ b with f32 accumulation and output (the card's bf16 GEMM; the CPU path is only for dry507.py)"""
    return torch.mm(a, b, out_dtype=F32) if a.is_cuda else torch.mm(a.float(), b.float())


def bf16_head():
    from safetensors import safe_open
    f = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
    with safe_open(f"{CK}/{f}", "pt") as h: return h.get_tensor("lm_head.weight").to(dev)


def head(spec):
    """-> W f32 [V, D] on the card: bf16 head, the shipped 2.50 head, or a decoded encode of w499 / w476 (scales applied, f16 rounded as the scorer)"""
    if spec == "bf16": return bf16_head().float()
    sys.path.insert(0, f"{W476}/code"); import headlab as L
    if spec == "shipped": Q, su, sv, _ = L.load_level(f"{L.LV['250']}/head", f"{L.LV['250']}/R16.npy")
    else:
        src, name = spec.split(":"); L.R = W499 if src == "w499" else W476
        try: Q, su, sv, _ = L.load_enc(name)
        finally: L.R = W476
    return Q.mul_(su).mul_(sv[:, None]).half().float()


def kl_grad(x, W, tid, tlp, pt, grad):
    """x [B, D] bf16; W [V, D] bf16 / f16 or f32 (f32: converted to bf16 a chunk at a time).  -> (KL per row [B] f32, g = dKL_mean/dz [B, V] bf16 or None)"""
    B = len(x); z = torch.empty(B, V, device=dev); wd = W.dtype if W.dtype in (BF, torch.float16) else BF; xw = x.to(wd)
    for c in range(0, V, CH):
        w = W[c:c + CH]; z[:, c:c + CH] = mm(xw, w.to(wd).T)
    zt = z.gather(1, tid); lse = torch.logsumexp(z, -1); z.scatter_(1, tid, float("-inf")); lst = torch.logsumexp(z, -1)
    lqh = zt - lse[:, None]; lqt = lst - lse; p = tlp.exp(); ptc = pt.clamp_min(0); S = p.sum(1) + ptc
    A = (p * (tlp - lqh)).sum(1) + torch.where(ptc > 0, ptc * (torch.log(ptc.clamp_min(1e-30)) - lqt), torch.zeros_like(ptc))
    kl = A / S - torch.log(S)
    if not grad: del z; return kl, None
    # target p~ = p / S on the top ids, (pt / S) q_j / q_tail elsewhere; dKL/dz = q - p~ (rows sum to 0)
    g = torch.empty(B, V, dtype=BF, device=dev); wt = (ptc / S)[:, None]
    for c in range(0, V, CH):
        zc = z[:, c:c + CH]; g[:, c:c + CH] = ((zc - lse[:, None]).exp_() - wt * (zc - lst[:, None]).exp_()).div_(B)
    del z; g.scatter_(1, tid, ((lqh.exp() - p / S[:, None]) / B).to(BF))
    return kl, g


def eval_set(Wf, rs, bs=1024):
    """KL per row of rowset rs under head Wf (f32 or bf16) -> numpy f32"""
    Wb = Wf if Wf.dtype in (BF, torch.float16) else Wf.to(BF); out = np.empty(len(rs), np.float32)
    for i in range(0, len(rs), bs):
        x, tid, tlp, pt = rs.batch(np.arange(i, min(len(rs), i + bs)), dev); out[i:i + len(x)] = kl_grad(x, Wb, tid, tlp, pt, False)[0].float().cpu().numpy()
    del Wb; return out


def summarize(k, rs):
    d = np.bincount(rs.doc, k.astype(np.float64), rs.ndoc); n = np.bincount(rs.doc, minlength=rs.ndoc); ty = np.array(rs.kinds); o = {"all": float(d.sum() / n.sum())}
    for t in sorted(set(rs.kinds)): m = ty == t; o[t] = float(d[m].sum() / max(1, n[m].sum()))
    return o, d


def groups():
    F = torch.from_numpy(np.load(f"{W476}/out/fisher-qadgen.npy")).to(dev); rk = torch.empty(V, dtype=torch.long, device=dev); rk[F.argsort(descending=True)] = torch.arange(V, device=dev)
    return torch.where(rk < 1000, 0, torch.where(rk < 32768, 1, 2))      # frequent (top 1k by the qad pool's Fisher) / middle (to 32k) / rare


def main(cfg, out):
    c = dict(DEF); c.update(cfg); os.makedirs(out, exist_ok=True); t0 = time.time(); json.dump(c, open(f"{out}/config.json", "w"), indent=1)
    tr = load(c["train"]); cv = load(c["curve"]); rng = np.random.default_rng(c["seed"])
    order = rng.permutation(len(tr)); N0 = min(c["rows"], len(tr)); order = order[:N0]; trs = tr.take(np.sort(order)) if c["eval_train"] else None
    total = N0 * c["epochs"]; print(f"train {tr.name} {N0} rows x {c['epochs']}, curve {cv.name} {len(cv)} rows, {time.time() - t0:.0f} s", flush=True)
    W0 = head(c["w0"]).to(BF); W = head(c["init"]); grp = groups(); w0n = torch.zeros(3, dtype=torch.float64, device=dev)
    for a in range(0, V, CH): w0n += torch.bincount(grp[a:a + CH], W0[a:a + CH].float().square().sum(1).double(), 3)
    sub = torch.from_numpy(np.sort(rng.choice(len(tr), min(len(tr), 65536), replace=False)))
    Hm = torch.zeros(D, D, dtype=torch.float64, device=dev)
    for a in range(0, len(sub), 8192): x = tr.X[sub[a:a + 8192]].to(dev).double(); Hm += x.T @ x
    Hm /= len(sub); Hbar = float(Hm.diagonal().mean()); alpha = Hbar * c["shrink"] / N0
    P = torch.linalg.inv(Hm + c["psgd_damp"] * Hbar * torch.eye(D, dtype=torch.float64, device=dev)).float() if c["opt"] == "psgd" else None; del Hm
    if c["opt"] == "adam": m1, m2 = torch.zeros_like(W), torch.zeros_like(W)
    else: m1, m2 = torch.zeros_like(W), None
    E = W.clone(); bs = c["batch"]; be = 0.5 ** (bs / c["avg_half"])
    cf = open(f"{out}/curve.jsonl", "w"); sf = open(f"{out}/steps.jsonl", "w"); docs = {}; best = (float("inf"), None, None)

    def lr_at(r):
        if c["sched"] == "range": return c["lr_lo"] * (c["lr_hi"] / c["lr_lo"]) ** (r / total)
        w = min(1.0, (r + bs) / c["warm_rows"]) if c["warm_rows"] else 1.0; f = r / total
        return c["lr"] * w * {"const": 1.0, "cos": 0.5 * (1 + math.cos(math.pi * f)), "lin": 1 - f}[c["sched"]]

    def dist():
        d = torch.zeros(3, dtype=torch.float64, device=dev); mx = 0.0
        for a in range(0, V, CH):
            e = (W[a:a + CH] - W0[a:a + CH].float()).square().sum(1); d += torch.bincount(grp[a:a + CH], e.double(), 3)
            mx = max(mx, float((e / W0[a:a + CH].float().square().sum(1).clamp_min(1e-30)).max().sqrt()))
        return [float(v) for v in (d / w0n).sqrt()], mx

    def point(rows, info):
        nonlocal best
        kr = eval_set(W, cv); ka = eval_set(E, cv); sr, dr = summarize(kr, cv); sa, da = summarize(ka, cv); dg, mx = dist()
        L = dict(rows=rows, **info, curve_raw=sr, curve_avg=sa, dist_freq_mid_rare=dg, max_row_change=mx, s=round(time.time() - t0, 1))
        if trs is not None: L["train_set_raw"] = summarize(eval_set(W, trs), trs)[0]["all"]
        cf.write(json.dumps(L) + "\n"); cf.flush()
        print(f"rows {rows:8d} lr {info.get('lr', 0):.3g} train {info.get('train_kl', float('nan')):.5f} curve raw {sr['all']:.5f} avg {sa['all']:.5f} dist {dg[0]:.2e}/{dg[1]:.2e}/{dg[2]:.2e} {L['s']} s", flush=True)
        if rows == 0: docs["step0"] = dr
        docs["last_raw"], docs["last_avg"] = dr, da
        for k, s_, d, w in (("raw", sr, dr, W), ("avg", sa, da, E)):
            if s_["all"] < best[0]:
                best = (s_["all"], k, rows); docs["best"] = d
                if c["ckpt"]: torch.save(w.to(BF).cpu(), f"{out}/best.pt.part"); os.replace(f"{out}/best.pt.part", f"{out}/best.pt")
        return sr["all"]

    point(0, dict(lr=0.0)); rows = 0; step = 0; acc = []; kl0 = None; sm = None; status = "done"; nan = 0
    for ep in range(c["epochs"]):
        for a in range(0, N0 - bs + 1, bs):
            lr = lr_at(rows); x, tid, tlp, pt = tr.batch(order[a:a + bs], dev); kl, g = kl_grad(x, W, tid, tlp, pt, True); k = float(kl.mean())
            if not math.isfinite(k): nan += 1; status = "nan"; print("NaN at rows", rows, flush=True); break
            kl0 = kl0 or k; sm = k if sm is None else 0.9 * sm + 0.1 * k
            xp = x if P is None else (x.float() @ P).to(BF); gn = torch.zeros((), dtype=torch.float64, device=dev); sn = gn.clone(); step += 1
            b1, b2 = c["adam_b1"], c["adam_b2"]
            for v0 in range(0, V, CH):
                sl = slice(v0, v0 + CH); G = mm(g[:, sl].T, xp); w = W[sl]
                if c["opt"] == "adam":
                    if alpha: G.add_(w - W0[sl].float(), alpha=alpha)
                    gn += G.square().sum(dtype=torch.float64); m1[sl].mul_(b1).add_(G, alpha=1 - b1); m2[sl].mul_(b2).addcmul_(G, G, value=1 - b2)
                    u = (m1[sl] / (1 - b1 ** step)).div_((m2[sl] / (1 - b2 ** step)).sqrt_().add_(c["adam_eps"])).mul_(lr)
                else:
                    gn += G.square().sum(dtype=torch.float64); m1[sl].mul_(c["psgd_mom"]).add_(G); u = m1[sl] * lr
                    if alpha: u.add_(w - W0[sl].float(), alpha=lr * alpha / ((1 + c["psgd_damp"]) * Hbar))
                sn += u.square().sum(dtype=torch.float64); w.sub_(u); E[sl].lerp_(w, 1 - be); del G, u
            del g; rows += bs; acc.append(k)
            sf.write(json.dumps(dict(rows=rows, lr=lr, train_kl=k, gnorm=float(gn.sqrt()), step_norm=float(sn.sqrt()))) + "\n")
            if sm > c["div"] * kl0: status = "diverged"; print(f"diverged at rows {rows}, lr {lr:.3g}, smoothed train KL {sm:.4f} > {c['div']} x {kl0:.4f}", flush=True); break
            if rows % c["eval_rows"] < bs:
                sf.flush(); point(rows, dict(lr=lr, train_kl=float(np.mean(acc)), gnorm=float(gn.sqrt()), step_norm=float(sn.sqrt()), nan=nan, clip=0, epoch=ep)); acc = []
            if time.time() - t0 > c["limit_s"]: status = "time"; break
        if status != "done": break
    if acc or status != "done":
        try: point(rows, dict(lr=lr_at(rows), train_kl=float(np.mean(acc)) if acc else float("nan"), nan=nan, clip=0, status=status))
        except Exception as e: print("final point failed:", e, flush=True)
    if c["ckpt"]: torch.save(W.to(BF).cpu(), f"{out}/last.pt.part"); os.replace(f"{out}/last.pt.part", f"{out}/last.pt")
    np.savez(f"{out}/docs.npz", rows_per_doc=np.bincount(cv.doc, minlength=cv.ndoc), kinds=np.array(cv.kinds), doc_ids=np.array(cv.doc_ids), **docs)
    S = dict(status=status, rows=rows, steps=step, best=dict(kl=best[0], which=best[1], rows=best[2]), kl_step0=float(docs["step0"].sum() / len(cv)), alpha=alpha, Hbar=Hbar, s=round(time.time() - t0, 1))
    json.dump(S, open(f"{out}/summary.json.part", "w"), indent=1); os.replace(f"{out}/summary.json.part", f"{out}/summary.json"); print("FTR DONE", json.dumps(S), flush=True)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])), sys.argv[2])
