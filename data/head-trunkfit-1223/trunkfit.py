"""trunkfit.py (lead, 12-23) -- can the shipped 27B head's scales absorb part of the TRUNK's error?  One Gauss-Newton step on the whole model's KL at the student's own states (w476's stored fit slice):
C = 5,120 log input scales, G = 64 log gains of token groups (by Fisher rank), B = 64 group biases (reference only, no slot in the format).  Fisher from sampled labels.  Damping and strength are chosen by fitting on one half of the
documents and predicting the other half (quadratic), before the judge slice is read.  Codes unchanged.  Base = shipped + unbias 1.5."""
import sys, threading, fcntl, os, time, json
box, ev = [], threading.Event()
def wait(n):
    f = open(f"locks/card{n}.lock", "a"); fcntl.flock(f, fcntl.LOCK_EX)
    if not box: box.append((n, f)); ev.set()
    else: fcntl.flock(f, fcntl.LOCK_UN); f.close()
for n in range(4): threading.Thread(target=wait, args=(n,), daemon=True).start()
ev.wait(); card, lf = box[0]; os.environ["ROCR_VISIBLE_DEVICES"] = os.environ.get("MAP", "0,1,2,3").split(",")[card]; os.environ.pop("HIP_VISIBLE_DEVICES", None); t0 = time.time(); print("card", card, flush=True)
sys.path.insert(0, "w476/code"); from headlab import *
Wt = wref(); Hc = hessian(); F = torch.from_numpy(np.load(f"{R}/out/fisher-qadgen.npy")).to(dev); rk = torch.empty(V, dtype=torch.long, device=dev); rk[F.argsort(descending=True)] = torch.arange(V, device=dev)
ng = 64; grp = (torch.log2(rk.float() + 1) / np.log2(V + 1) * ng).long().clamp(max=ng - 1); grp = torch.unique(grp, return_inverse=True)[1]; ng = int(grp.max()) + 1; M = torch.zeros(V, ng, device=dev); M[torch.arange(V, device=dev), grp] = 1; print("groups", ng)
NP = D + 2 * ng; SETS = {"C": slice(0, D), "G": slice(D, D + ng), "CG": slice(0, D + ng), "CGB": slice(0, NP)}; RES = {}
for L in sys.argv[1:]:
    q0, su, sv, K = load_level(f"{LV[L]}/head", f"{LV[L]}/R16.npy"); s = HeadState(Wt, q0, su, sv, Hc); tool("unbias", s, strength=1.5); W0 = s.Q(0).half(); Ws = (sv[:, None] * q0 * su[None]).half(); del s, q0; torch.cuda.empty_cache()
    ref = Ref("fit", Wt); X = states("s" + L, "fit"); g = np.array([d["gen"] for d in docs("fit")]); half = torch.from_numpy(np.repeat(np.arange(len(g)) % 2, g)).to(dev); assert len(half) == len(X)
    gr = torch.zeros(2, NP, dtype=torch.float64, device=dev); H = torch.zeros(2, NP, NP, device=dev); torch.manual_seed(0); Wf = W0.float()
    for i, x, lp, p, _ in ref.chunks(X, 192):
        z = mm(x, W0); q = torch.softmax(z, -1); xf = x.float(); h = half[i:i + len(x)]; e = q - p
        r = torch.cat([(e @ Wf) * xf, (e * z) @ M, e @ M], 1); qW = q @ Wf; qz = (q * z) @ M; qm = q @ M; y = torch.multinomial(q, 2, replacement=True)
        for k in range(2):
            yk = y[:, k]; ze = z.gather(1, yk[:, None]); one = M[yk]; d = torch.cat([(Wf[yk] - qW) * xf, one * ze - qz, one - qm], 1)
            for a in (0, 1): m = h == a; H[a] += d[m].T @ d[m] / 2
        for a in (0, 1): gr[a] += r[h == a].sum(0, dtype=torch.float64)
    n = torch.tensor([(half == a).sum() for a in (0, 1)], device=dev).double(); print(L, "fit pass", round(time.time() - t0), "s, rows", n.tolist(), flush=True); del Wf
    G_ = [gr[a] / n[a] for a in (0, 1)]; H_ = [H[a].double() / n[a] for a in (0, 1)]; heads = {}; best = {}
    for nm, sl in SETS.items():
        tab = []
        for lam in (.01, .03, .1, .3, 1, 3, 10, 30, 100):
            pr = []; own = []
            for a in (0, 1):
                A = H_[a][sl, sl]; dg = A.diagonal(); t = -torch.linalg.solve(A + torch.diag(lam * dg + 1e-3 * dg.mean()), G_[a][sl]); b = 1 - a; u = G_[b][sl] @ t; v = t @ H_[b][sl, sl] @ t; pr.append((float(u), float(v))); own.append(float(G_[a][sl] @ t + .5 * t @ A @ t))
            for st in (.25, .5, 1): tab.append((sum(st * u + .5 * st * st * v for u, v in pr) / 2, lam, st, sum(own) / 2))
        o, lam, st, own = min(tab); best[nm] = dict(pred_other_half=o, own_half=own, lam=lam, strength=st); A = (H_[0] + H_[1])[sl, sl] / 2; gg = (G_[0] + G_[1])[sl] / 2; dg = A.diagonal(); t = -st * torch.linalg.solve(A + torch.diag(lam * dg + 1e-3 * dg.mean()), gg)
        f = torch.zeros(NP, dtype=torch.float64, device=dev); f[sl] = t; best[nm]["size"] = [float(f[:D].abs().median()), float(f[:D].abs().max()), float(f[D:D + ng].abs().max())]
        heads[nm] = ((W0.float() * f[:D].float().exp()[None] * f[D:D + ng].float().exp()[grp][:, None]).half().cpu(), f[D + ng:].float()[grp] if nm == "CGB" else None); print(L, nm, json.dumps(best[nm]), flush=True)
    del H, H_, X, ref; torch.cuda.empty_cache(); J = Ref("judge", Wt); XJ = states("s" + L, "judge"); XT = states("t", "judge"); O = {}; OT = {}
    B = [(Ws, {"shipped": (None, None)}), (W0, {"unbias": (None, None)})]; B += [(w.to(dev), {k: (None, b)}) for k, (w, b) in list(heads.items())[:2]]; O.update(score(J, XJ, B)); OT.update(score(J, XT, B)); B = [(w.to(dev), {k: (None, b)}) for k, (w, b) in list(heads.items())[2:]]; O.update(score(J, XJ, B)); OT.update(score(J, XT, B)); del B; torch.cuda.empty_cache()
    print(f"== {L} whole-model KL, judge, over unbias"); r1 = report(O, "judge", "unbias"); show(r1); print(f"== {L} head only"); r2 = report(OT, "judge", "unbias"); show(r2); RES[L] = dict(best=best, whole=r1, head=r2); json.dump(RES, open("w499/lead-trunkfit.json", "w")); print(L, "done", round(time.time() - t0), "s", flush=True)
    del Ws, W0, heads; torch.cuda.empty_cache()
print("TRUNKFIT DONE")
