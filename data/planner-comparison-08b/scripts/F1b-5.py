"""round 3 (output side): (D1) per-channel final-norm gain by a p-weighted ridge toward the teacher's log-probs, (B) weighted ridge of the most probable tokens' table rows
toward the teacher's logits; each step is kept only if a balanced KL objective on held-out fit documents improves."""
import math, time
import numpy as np
import torch
from ktqar.wsp import fwsp

BF = torch.bfloat16
T0 = time.time()
GROUPS = ("general", "multilingual", "code", "chat", "math", "tools")
NTOK, PRIOR_ROW, PRIOR_FN = 128, 0.3, 0.02


def el(): return f"[{time.time() - T0:.0f}s]"


def group_of(cat):
    if cat in ("multilingual", "code", "chat", "tools"): return cat
    if cat in ("math", "reasoning"): return "math"
    return "general"


@torch.no_grad()
def fnorm_ls(ws, H, tid, tlp, pt, stride=2, R=128, clip_r=4.0):
    """normal equations of  min_d  sum_rows sum_{v in top-K + tail} p_t(v) (log p_t(v) - log p_s(v) - sum_c d_c a_c (W_vc - Wbar_c))^2 :
    d_c = the relative change of final-norm gain c, a = the student's final hidden (post norm), Wbar = E_{p_s} W (the normaliser's move)."""
    Wf = ws.model.head.float(); n = H.shape[1]; dev = H.device
    G = torch.zeros(n, n, dtype=torch.float64, device=dev); b = torch.zeros(n, dtype=torch.float64, device=dev)
    idx = torch.arange(0, len(H), stride, device=dev)
    for c in range(0, len(idx), R):
        ii = idx[c:c + R]; a = H[ii].float(); ti = tid[ii]; tl = tlp[ii]; ptl = pt[ii].clamp_min(0)
        z = a @ Wf.T; lse = torch.logsumexp(z, -1, keepdim=True); ps = torch.softmax(z, -1)
        Wbar = ps @ Wf
        lq = z.gather(1, ti) - lse; p = tl.exp(); psK = lq.exp()
        del z, ps
        r = (tl - lq).clamp(-clip_r, clip_r)
        WK = Wf[ti]
        F = a[:, None, :] * (WK - Wbar[:, None, :]); Fw = F * p[..., None]
        G += (F.reshape(-1, n).T @ Fw.reshape(-1, n)).double(); b += (Fw * r[..., None]).sum((0, 1)).double()
        pst = (1 - psK.sum(1)).clamp_min(1e-6)
        Wt = (Wbar - (psK[..., None] * WK).sum(1)) / pst[:, None]
        Ft = a * (Wt - Wbar); rt = (torch.log(ptl.clamp_min(1e-30)) - pst.log()).clamp(-clip_r, clip_r) * (ptl > 0)
        G += (Ft.T @ (Ft * ptl[:, None])).double(); b += (Ft * (ptl * rt)[:, None]).sum(0).double()
        del WK, F, Fw
    lam = PRIOR_FN * float(G.diagonal().mean())
    d = torch.linalg.solve(G + lam * torch.eye(n, dtype=G.dtype, device=dev), b)
    return d.float().cpu()


@torch.no_grad()
def row_fit(ws, H, tid, tlp, ntok, priors, R=512, clip_r=4.0, pmin=1e-3, min_rows=64):
    """per token v (the ntok tokens with the most teacher probability mass): dw_v = argmin sum_rows w (t - h.dw)^2 + lam |dw|^2, t = the logit move that brings
    p_s(v) to the teacher's p_t(v) (rows where v is outside the teacher's top-K: only down to the K-th probability), w = p(1-p) at the mid probability."""
    m = ws.model; dev = H.device; V = m.head.shape[0]
    mass = torch.zeros(V, device=dev).index_add_(0, tid.flatten(), tlp.exp().flatten())
    tokens = mass.topk(ntok).indices
    if ws.level.emb_rows is not None:                       # rows already edited by an earlier round stay as they are
        done = ws.level.emb_rows[0].to(dev); tokens = tokens[~torch.isin(tokens, done)]
    N = len(tokens)
    tokmap = torch.full((V,), -1, dtype=torch.long, device=dev); tokmap[tokens] = torch.arange(N, device=dev)
    PS = torch.empty(len(H), N, device=dev); PT = torch.zeros(len(H), N, device=dev); INK = torch.zeros(len(H), N, device=dev)
    for c in range(0, len(H), R):
        z = m.logits(H[c:c + R]); lse = torch.logsumexp(z, -1, keepdim=True)
        PS[c:c + R] = (z[:, tokens] - lse).exp()
        ix = tokmap[tid[c:c + R]]; ok = (ix >= 0).float(); ix = ix.clamp_min(0)
        PT[c:c + R] = torch.zeros(len(ix), N, device=dev).scatter_add_(1, ix, tlp[c:c + R].exp() * ok)
        INK[c:c + R] = torch.zeros(len(ix), N, device=dev).scatter_add_(1, ix, ok)
        del z
    pK = tlp[:, -1].exp(); Hf = H.float(); n = Hf.shape[1]
    dW = {p: torch.zeros(N, n) for p in priors}; used = 0
    eye = torch.eye(n, dtype=torch.float64, device=dev)
    for j in range(N):
        ps = PS[:, j]; tg = torch.where(INK[:, j] > 0, PT[:, j], torch.minimum(ps, pK))
        sel = torch.nonzero(torch.maximum(ps, tg) > pmin).flatten()
        if len(sel) < min_rows: continue
        p1, p2 = ps[sel].clamp_min(1e-9), tg[sel].clamp_min(1e-9)
        pm = 0.5 * (p1 + p2); om = pm * (1 - pm)
        t = ((p2.log() - p1.log()) / (1 - pm).clamp_min(0.2)).clamp(-clip_r, clip_r)
        G = torch.zeros(n, n, dtype=torch.float64, device=dev); b = torch.zeros(n, dtype=torch.float64, device=dev)
        for c in range(0, len(sel), 8192):
            hh = Hf[sel[c:c + 8192]]; w = om[c:c + 8192]
            G += (hh.T @ (hh * w[:, None])).double(); b += (hh * (w * t[c:c + 8192])[:, None]).sum(0).double()
        md = float(G.diagonal().mean()) + 1e-12
        for p in priors: dW[p][j] = torch.linalg.solve(G + p * md * eye, b).float().cpu()
        used += 1
    return tokens.cpu(), dW, used, mass[tokens].cpu() / float(mass.sum())


PRIORS = (3.0, 10.0)
TOP, NA = 1024, 384                 # ranks by teacher mass: the new tokens among the top TOP; set A = the first NA of them, set B = all
LIMIT = 150                         # no new held-out read after this many seconds


def edit(ws):
    N = ws.n_docs(); cpu = ws.dev.type == "cpu"; g = ws.gold
    grp = [group_of(d.get("category")) for d in g.docs]
    extra = lambda res: [i for i in range(N) if i % 6 in res and grp[i % len(grp)] in ("code", "tools")]
    EV = list(range(3, N, 6)) + extra((4, 5)); evs = set(EV)
    FIT = [i for i in range(N) if i not in evs]
    ref = {}
    def ev(tag):
        r = ws.kl(EV, 1024); pd = r["per_doc"]; k = np.asarray(pd["kl_sum"]) / np.asarray(pd["rows"])
        if not ref: ref["k"] = k; ref["kl"] = r["kl"]; ref["g"] = np.asarray([grp[i % len(grp)] for i in pd["doc"]])
        rat = k / ref["k"]; pooled = r["kl"] / ref["kl"]; J = 0.5 * pooled + 0.5 * float(np.clip(rat, 0.5, 1.5).mean())
        bg = " ".join(f"{gn[:4]} {np.mean(rat[ref['g'] == gn]):.3f}" for gn in GROUPS if (ref["g"] == gn).any())
        print(el(), f"{tag:30s} J {J:.4f} pooled {pooled:.4f} med {np.median(rat):.4f} worse {np.mean(rat > 1):.2f} | {bg}", flush=True)
        return J
    J0 = ev("base")
    H, tid, tlp, pt = fwsp._head_rows_data(ws, FIT, 1024)
    print(el(), "head rows", tuple(H.shape), "fit docs", len(FIT), "rows already edited", 0 if ws.level.emb_rows is None else len(ws.level.emb_rows[0]))
    tokens, dW, used, share = row_fit(ws, H, tid, tlp, TOP, PRIORS, min_rows=8 if cpu else 64)
    del H, tid, tlp, pt
    if ws.dev.type == "cuda": torch.cuda.empty_cache()
    W0 = ws.level.get_embedding_rows(tokens.tolist()); na = min(NA, len(tokens))
    for p in PRIORS:
        rel = dW[p].norm(dim=1) / W0.norm(dim=1)
        print(el(), f"prior {p}: {used}/{len(tokens)} new tokens, mass share A {float(share[:na].sum()):.3f} B {float(share.sum()):.3f}, relative row change A {float(rel[:na].mean()):.4f} rest {float(rel[na:].mean()):.4f} max {float(rel.max()):.4f}")
    orig = ws.level.emb_rows; res = {}
    def delta(p, st, s):
        d = s * dW[p]
        if st == "A": d = d.clone(); d[na:] = 0
        return d
    def tryit(p, st, s):
        if time.time() - T0 > LIMIT: print("time guard"); return
        ws.set_embedding_rows(tokens.tolist(), W0 + delta(p, st, s)); res[(p, st, s)] = ev(f"rows prior={p} set={st} s={s}")
    tryit(3.0, "B", 1.0); tryit(10.0, "B", 1.0); tryit(3.0, "A", 1.0)
    if res:
        kb = min(res, key=res.get); tryit(kb[0], kb[1], 0.6)
        tryit(10.0 if kb[0] == 3.0 else 3.0, "A" if kb[1] == "B" else "B", 1.0) if (10.0 if kb[0] == 3.0 else 3.0, "A" if kb[1] == "B" else "B", 1.0) not in res else None
    kb = min(res, key=res.get) if res else None
    if kb and res[kb] < J0 - 0.002:
        d = delta(*kb); keep = d.abs().sum(1) > 0
        ws.level.emb_rows = orig; ws._model = None
        ws.set_embedding_rows(tokens[keep].tolist(), (W0 + d)[keep]); print(f"  -> rows prior={kb[0]} set={kb[1]} s={kb[2]} (J {res[kb]:.4f}), {int(keep.sum())} rows")
    else:
        ws.level.emb_rows = orig; ws._model = None; print("  -> rows rejected")
