#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fit364.py (w364, INDEX #354) -- the combined allocation-price model (RULES.md): designed multi-unit reads + gradient prices in one hierarchical Gaussian model, CPU only.

  y_m = c0 + lam * bits_m + sum_i Delta_mi beta_i + eps_m,   beta_i = a_band(i) + (bbar + d_fam(i)) g_i + u_i
  a_band ~ N(0, sa^2), d_fam ~ N(0, sb^2), u_i ~ N(0, tau^2), eps ~ N(0, Omega + sx^2 I)  (Omega = the joint document-bootstrap covariance of the responses, ana364.py)
  c0, lam, bbar: vague normal priors, all integrated out with the random effects: y ~ N(0, S(theta)), theta = (sa, sb, tau, sx) sampled by adaptive random-walk Metropolis on the exact
  marginal likelihood (half-normal hyperpriors), 8 chains; per theta draw the Gaussian posterior of every beta_i and the posterior predictive of held-out mixes.

  fit364.py synth            simulate from the model on the real design / prices and check recovery, coverage, the model comparison (no data used)
  fit364.py fit  --y y364.json [--spec full|band|grad|bandgrad] [--g g2|g1|both] [--noomega]   fit the design mixes (D*, W*), validate on the held-out H*, write the report json
"""
import argparse, json, math, os, sys
import numpy as np
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
SD_C0, SD_LAM, SD_B, HP = 1.0, 0.1, 20.0, {"sa": 0.01, "sb": 1.0, "tau": 0.01, "sx": 0.02}      # prior sd of c0 / lam (per 0.001 of bits) / bbar; half-normal scales of the hyperparameters
SPECS = {"full": dict(a=True, g=True, u=True), "band": dict(a=True, g=False, u=False), "grad": dict(a=False, g=True, u=False), "bandgrad": dict(a=True, g=True, u=False)}


# ------------------------------------------------------------------ data
class Design:
    """units (units364.json), mixes (design364.json): Delta[m, i] steps, bits[m], band / family indices, price vectors"""
    def __init__(self, units_json=f"{ROOT}/data/w364/units364.json", design_json=f"{ROOT}/data/w364/design/design364.json"):
        U = json.load(open(units_json))["units"]; des = json.load(open(design_json)); self.U = U; self.des = des
        self.bands = des["bands"]; bi = {b: i for i, b in enumerate(self.bands)}; self.band = np.array([bi[u["band"]] for u in U])
        self.fams = sorted({u["family"] for u in U}); fi = {f: i for i, f in enumerate(self.fams)}; self.fam = np.array([fi[u["family"]] for u in U])
        self.numel = np.array([u["numel"] for u in U], float); self.Ks = np.array([u["K_s"] for u in U])
        self.dm = np.array([u["K_m"] for u in U]) - self.Ks; self.dp = np.array([u["K_p"] for u in U]) - self.Ks
        self.g = {"g2": np.array([u["g2"] for u in U]), "g1": np.array([u["g1"] for u in U])}
        self.ids = list(des["mixes"]); S = np.array([des["mixes"][m]["sign"] for m in self.ids])
        self.Delta = np.where(S > 0, self.dp, self.dm)
        self.bits = (self.Delta * self.numel).sum(1) / (self.numel * self.Ks).sum() / 1e-3        # relative bit imbalance in units of 0.001
        self.kind = {m: des["mixes"][m]["kind"] for m in self.ids}
        self.nb, self.nf, self.N = len(self.bands), len(self.fams), len(U)
        self.B = np.eye(self.nb)[self.band]; self.F = np.eye(self.nf)[self.fam]

    def rows(self, ids): return [self.ids.index(m) for m in ids]


def inter_columns(dz, ix):
    """the two pooled band-pair interaction regressors of RULES.md: sum over band pairs of the same family (different depth) / of the same depth band (different family) of s_b s_b',
    s_b = the band's mean step / 0.5 (+-1 for the band-level mixes)"""
    D = dz.Delta[ix]; sb = (D @ dz.B) / dz.B.sum(0)[None, :] / 0.5; fam = [b.split("-")[0] for b in dz.bands]; dep = [b.split("-")[1] if "-" in b else None for b in dz.bands]
    c1 = np.zeros(len(ix)); c2 = np.zeros(len(ix))
    for i in range(dz.nb):
        for j in range(i + 1, dz.nb):
            if fam[i] == fam[j]: c1 += sb[:, i] * sb[:, j]
            elif dep[i] is not None and dep[i] == dep[j]: c2 += sb[:, i] * sb[:, j]
    return c1, c2


def terms(dz, ix, spec, gname):
    """Gram matrices (over the mixes ix) of every random / vague term of the model: dict name -> M x M (theta-free)"""
    D = dz.Delta[ix]; T = {}
    T["c0"] = SD_C0 ** 2 * np.ones((len(ix), len(ix)))
    x = dz.bits[ix]; T["lam"] = SD_LAM ** 2 * np.outer(x, x)
    gs = [dz.g[n] for n in (["g2", "g1"] if gname == "both" else [gname])] if spec["g"] else []
    for n, g in zip(["g2", "g1"] if gname == "both" else [gname], gs):
        v = D @ g; T[f"b_{n}"] = SD_B ** 2 * np.outer(v, v)
    if spec.get("inter"):
        for n, v in zip(("i_same_family", "i_same_depth"), inter_columns(dz, ix)): T[n] = SD_B ** 2 * np.outer(v, v)       # vague (b_ prefix rule: any key starting with i_ is a fixed term)
    if spec["a"]: Z = D @ dz.B; T["sa"] = Z @ Z.T
    if spec["g"]:
        Z = np.hstack([D * g[None, :] @ dz.F for g in gs]); T["sb"] = Z @ Z.T
    if spec["u"]: T["tau"] = D @ D.T
    return T


def cov(T, th, Om):
    S = sum(v for k, v in T.items() if k in ("c0", "lam") or k.startswith(("b_", "i_")))
    for k in ("sa", "sb", "tau"):
        if k in T: S = S + th[k] ** 2 * T[k]
    return S + Om + th["sx"] ** 2 * np.eye(len(Om))


def free(spec): return [k for k, on in (("sa", spec["a"]), ("sb", spec["g"]), ("tau", spec["u"])) if on] + ["sx"]


def logpost(lth, names, T, Om, y):
    th = dict(zip(names, np.exp(lth)))
    lp = sum(-0.5 * (th[k] / HP[k]) ** 2 + lth[i] for i, k in enumerate(names))              # half-normal + log-Jacobian
    try: c = cho_factor(cov(T, th, Om), lower=True)
    except np.linalg.LinAlgError: return -np.inf
    r = cho_solve(c, y)
    return lp - 0.5 * float(y @ r) - float(np.log(np.diag(c[0])).sum())


def mcmc(names, T, Om, y, chains=8, n=6000, burn=1500, seed=0):
    """adaptive random-walk Metropolis on log(theta): proposal covariance re-estimated from the burn-in history every 50 steps (Haario-style, 2.38^2 / d)"""
    rng = np.random.default_rng(seed); d = len(names); out = []
    for ch in range(chains):
        x = np.log([HP[k] * rng.uniform(0.2, 1.0) for k in names]); lp = logpost(x, names, T, Om, y); C = np.eye(d) * 0.1; xs = []; hist = []
        for t in range(n + burn):
            prop = rng.multivariate_normal(x, C * 2.38 ** 2 / d)
            lq = logpost(prop, names, T, Om, y)
            if math.log(rng.uniform()) < lq - lp: x, lp = prop, lq
            if t < burn:
                hist.append(x.copy())
                if t >= 100 and t % 50 == 0: C = np.cov(np.array(hist[len(hist) // 2:]).T).reshape(d, d) + 1e-4 * np.eye(d)
            else: xs.append(x.copy())
        out.append(np.array(xs))
    X = np.array(out)                                                                           # chains x draws x d (log scale)
    m = X.mean(1); W = X.var(1, ddof=1).mean(0); Bn = X.shape[1] * m.var(0, ddof=1); rhat = np.sqrt(((X.shape[1] - 1) / X.shape[1] * W + Bn / X.shape[1]) / W)
    return X.reshape(-1, d), dict(zip(names, rhat.tolist()))


def reml(names, T, Om, y):
    """the restricted-likelihood point estimate (flat hyperpriors, vague fixed effects integrated = REML), best of several starts"""
    best = None
    for s in range(6):
        x0 = np.log([HP[k] * (0.1 + 0.4 * s) for k in names])
        def f(x):
            th = dict(zip(names, np.exp(np.clip(x, -12, 3)))); 
            try: c = cho_factor(cov(T, th, Om), lower=True)
            except np.linalg.LinAlgError: return 1e9
            return 0.5 * float(y @ cho_solve(c, y)) + float(np.log(np.diag(c[0])).sum())
        r = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=600))
        if best is None or r.fun < best.fun: best = r
    return dict(zip(names, np.exp(np.clip(best.x, -12, 3)).tolist())), float(best.fun)


# ------------------------------------------------------------------ prediction
def predict(dz, spec, gname, tr, te, y, Om, th_draws, names, rng, ndraw=300, nsamp=3):
    """posterior predictive of y[te] given y[tr] (joint Gaussian, theta draws): returns pooled samples [S, len(te)], mean of the conditional means, mean conditional sd"""
    ix = tr + te; T = terms(dz, ix, spec, gname); nt = len(tr); sel = rng.choice(len(th_draws), min(ndraw, len(th_draws)), replace=False)
    means, sds, samp = [], [], []
    for j in sel:
        th = dict(zip(names, np.exp(th_draws[j]))); S = cov(T, th, Om[np.ix_(ix, ix)])
        Stt, Sht, Shh = S[:nt, :nt], S[nt:, :nt], S[nt:, nt:]
        c = cho_factor(Stt, lower=True); mu = Sht @ cho_solve(c, y[tr]); V = Shh - Sht @ cho_solve(c, Sht.T)
        means.append(mu); sds.append(np.sqrt(np.maximum(np.diag(V), 0)))
        samp.append(rng.multivariate_normal(mu, (V + V.T) / 2 + 1e-12 * np.eye(len(te)), size=nsamp))
    return np.vstack(samp), np.mean(means, 0), np.mean(sds, 0)


def posterior_beta(dz, spec, gname, tr, y, Om, th, names):
    """E and Cov of the unit effects beta_i (336) given y[tr] at one theta: prior beta = B a + sum_n G_n (bbar_n 1 + d_fam,n) + u"""
    D = dz.Delta[tr]; T = terms(dz, tr, spec, gname); S = cov(T, dict(zip(names, th)), Om[np.ix_(tr, tr)]); N = dz.N
    Cb = np.zeros((N, N))
    thd = dict(zip(names, th))
    if spec["a"]: Cb += thd["sa"] ** 2 * (dz.B @ dz.B.T)
    for n in (["g2", "g1"] if gname == "both" else [gname]) if spec["g"] else []:
        g = dz.g[n]; Cb += SD_B ** 2 * np.outer(g, g) + thd["sb"] ** 2 * (g[:, None] * (dz.F @ dz.F.T) * g[None, :])
    if spec["u"]: Cb += thd["tau"] ** 2 * np.eye(N)
    Cby = Cb @ D.T; c = cho_factor(S, lower=True)
    return Cby @ cho_solve(c, y[tr]), Cb - Cby @ cho_solve(c, Cby.T)


def posterior_fixed(dz, spec, gname, tr, y, Om, th, names):
    """posterior mean / sd of c0, lam (per 0.001 of bits) and bbar_n (one per price used) at one theta, and the band effects a_band (mean, sd)"""
    D = dz.Delta[tr]; T = terms(dz, tr, spec, gname); thd = dict(zip(names, th)); S = cov(T, thd, Om[np.ix_(tr, tr)]); c = cho_factor(S, lower=True); Si_y = cho_solve(c, y[tr])
    out = {}; cols = {"c0": (np.ones(len(tr)), SD_C0), "lam": (dz.bits[tr], SD_LAM)}
    for n in (["g2", "g1"] if gname == "both" else [gname]) if spec["g"] else []: cols[f"b_{n}"] = (D @ dz.g[n], SD_B)
    for k, (v, sd) in cols.items():
        mean = sd ** 2 * float(v @ Si_y); var = sd ** 2 - sd ** 4 * float(v @ cho_solve(c, v)); out[k] = [mean, math.sqrt(max(var, 0))]
    if spec["a"]:
        Z = D @ dz.B; m = thd["sa"] ** 2 * (Z.T @ Si_y); V = thd["sa"] ** 2 * np.eye(dz.nb) - thd["sa"] ** 4 * Z.T @ cho_solve(c, Z)
        out["a_band"] = {b: [float(m[i]), float(math.sqrt(max(V[i, i], 0)))] for i, b in enumerate(dz.bands)}
    return out


def lomo(dz, spec, gname, tr, y, Om, thd, names):
    """leave-one-mix-out predictive log density per training mix at fixed hyperparameters thd (the interaction test: paired differences of two specs)"""
    T = terms(dz, tr, spec, gname); S = cov(T, dict(zip(names, thd)), Om[np.ix_(tr, tr)]); out = []
    for k in range(len(tr)):
        r = [j for j in range(len(tr)) if j != k]; c = cho_factor(S[np.ix_(r, r)], lower=True); s = S[k, r]; mu = float(s @ cho_solve(c, y[tr][r])); v = float(S[k, k] - s @ cho_solve(c, s))
        out.append(-0.5 * math.log(2 * math.pi * v) - 0.5 * (y[tr][k] - mu) ** 2 / v)
    return np.array(out)


def beta_samples(dz, spec, gname, tr, y, Om, th_draws, names, S=400, seed=7):
    """S draws of the 336 unit effects beta (one per sampled theta: the hyperparameter uncertainty is in the draws) -> (S, N) array; log-KL change per K of unit i"""
    rng = np.random.default_rng(seed); out = []
    for j in rng.choice(len(th_draws), min(S, len(th_draws)), replace=False):
        m, V = posterior_beta(dz, spec, gname, tr, y, Om, np.exp(th_draws[j]), names)
        out.append(rng.multivariate_normal(m, (V + V.T) / 2 + 1e-14 * np.eye(len(m))))
    return np.array(out)


def metrics(yh, mean, samp, ybar_ref):
    lo, hi = np.percentile(samp, [5, 95], axis=0)
    sse = float(((yh - mean) ** 2).sum()); sst = float(((yh - yh.mean()) ** 2).sum()); sst0 = float(((yh - ybar_ref) ** 2).sum())
    return {"inside90": int(((yh >= lo) & (yh <= hi)).sum()), "n": len(yh), "r2": 1 - sse / sst if sst > 0 else float("nan"), "r2_vs_trainmean": 1 - sse / sst0,
            "rmse": math.sqrt(sse / len(yh)), "pi_halfwidth": float(((hi - lo) / 2).mean()), "pred": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "y": yh.tolist()}


def run(dz, y, Om, spec_name, gname, tr_ids, te_ids, seed=0, chains=8, n=6000):
    spec = SPECS[spec_name]; tr, te = dz.rows(tr_ids), dz.rows(te_ids); names = free(spec)
    T = terms(dz, tr, spec, gname); draws, rhat = mcmc(names, T, Om[np.ix_(tr, tr)], y[tr], chains=chains, n=n, seed=seed)
    rng = np.random.default_rng(seed + 1); rec = {"spec": spec_name, "g": gname, "free": names, "rhat": rhat, "hyper_median": dict(zip(names, np.exp(np.median(draws, 0)).tolist())),
                                               "hyper_q05": dict(zip(names, np.exp(np.percentile(draws, 5, 0)).tolist())), "hyper_q95": dict(zip(names, np.exp(np.percentile(draws, 95, 0)).tolist()))}
    rec["reml"], rec["reml_nll"] = reml(names, T, Om[np.ix_(tr, tr)], y[tr])
    rec["fixed"] = posterior_fixed(dz, spec, gname, tr, y, Om, np.exp(np.median(draws, 0)), names)
    if spec_name == "full" and not spec.get("inter"):                      # the interaction test: LOMO log density with vs without the two pooled terms, at this fit's median hyperparameters
        thd = np.exp(np.median(draws, 0)); l0 = lomo(dz, spec, gname, tr, y, Om, thd, names); l1 = lomo(dz, dict(spec, inter=True), gname, tr, y, Om, thd, names)
        d = l1 - l0; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        rec["interaction_test"] = {"mean_dlogdens": float(d.mean()), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "keep": bool(np.percentile(bs, 5) > 0)}
    if te:
        samp, mean, sd = predict(dz, spec, gname, tr, te, y, Om, draws, names, rng)
        rec["heldout"] = metrics(y[te], mean, samp, float(y[tr].mean())); rec["heldout"]["ids"] = list(te_ids)
    return rec, draws, names


# ------------------------------------------------------------------ synthetic check
def synth(a):
    dz = Design(); rng = np.random.default_rng(a.seed); M = len(dz.ids)
    g2 = dz.g["g2"]
    tr_ids = [m for m in dz.ids if m[0] in "DW"]; te_ids = [m for m in dz.ids if m[0] == "H"]
    res = []
    for rep in range(a.reps):
        truth = dict(c0=0.15, lam=-0.0035, bbar=rng.uniform(2, 8), sa=0.004, sb=0.5, tau=0.002, sx=0.01)
        aband = rng.normal(0, truth["sa"], dz.nb); dfam = rng.normal(0, truth["sb"], dz.nf); u = rng.normal(0, truth["tau"], dz.N)
        beta = aband[dz.band] + (truth["bbar"] + dfam[dz.fam]) * g2 + u
        # noise: shared-document component (heavy-tailed docs: common to all mixes) + independent part; Omega = what a joint bootstrap would report
        Om = 0.0005 * np.ones((M, M)) + 0.0001 * np.eye(M); L = np.linalg.cholesky(Om)
        y = truth["c0"] + truth["lam"] * dz.bits + dz.Delta @ beta + L @ rng.normal(size=M) + rng.normal(0, truth["sx"], M)
        row = {"truth": truth}
        for sp, gn in (("full", "g2"), ("band", "g2"), ("grad", "g2"), ("bandgrad", "g2")):
            rec, draws, names = run(dz, y, Om, sp, gn, tr_ids, te_ids, seed=rep, chains=a.chains, n=a.n); h = rec["heldout"]
            row[sp] = {"fixed": {k: v for k, v in rec["fixed"].items() if k != "a_band"}, "inside": h["inside90"], "r2": h["r2"], "rmse": h["rmse"], "pi": h["pi_halfwidth"], "rhat_max": max(rec["rhat"].values()), "hyper": rec["hyper_median"]}
        res.append(row)
        print(f"rep {rep}: " + "  ".join(f"{sp} {row[sp]['inside']}/5 R2 {row[sp]['r2']:.2f}" for sp in ("full", "band", "grad", "bandgrad")), "| bbar", round(truth["bbar"], 1), "hyper full", {k: round(v, 4) for k, v in row["full"]["hyper"].items()}, "bbar est", [round(x, 2) for x in row["full"]["fixed"]["b_g2"]], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def fitcmd(a):
    dz = Design(); Y = json.load(open(a.y)); J = Y["_joint"]["f2cxA"]; ids = J["ids"]
    tr_ids = [m for m in ids if m[0] in ("DWH" if a.final else "DW")]; te_ids = [] if a.final else [m for m in ids if m[0] == "H"]
    allids = [m for m in dz.ids if m in ids]; need = [m for m in dz.ids if m[0] in "DWH"]
    y = np.full(len(dz.ids), np.nan); Om = np.zeros((len(dz.ids), len(dz.ids)))
    pos = {m: i for i, m in enumerate(ids)}; C = np.array(J["cov"])
    for m in ids:
        y[dz.ids.index(m)] = J["y"][pos[m]]
        for n in ids: Om[dz.ids.index(m), dz.ids.index(n)] = C[pos[m], pos[n]]
    if a.noomega: Om = np.diag(np.diag(Om))
    out = {"n_train": len(tr_ids), "n_heldout": len(te_ids), "noomega": a.noomega, "models": {}}
    for sp, gn in [(s.split(":")[0], (s.split(":") + ["g2"])[1]) for s in a.models.split(",")]:
        rec, draws, names = run(dz, y, Om, sp, gn, tr_ids, te_ids, chains=a.chains, n=a.n); out["models"][f"{sp}:{gn}"] = rec
        if a.final and sp == "full":
            bs = beta_samples(dz, SPECS[sp], gn, dz.rows(tr_ids), y, Om, draws, names); np.save(a.out + f".beta-{gn}.npy", bs)
            rec["beta_summary"] = {"mean_over_units": float(bs.mean()), "sd_across_draws_median": float(np.median(bs.std(0)))}
        print(sp, gn, "hyper", {k: round(v, 5) for k, v in rec["hyper_median"].items()}, "rhat", {k: round(v, 3) for k, v in rec["rhat"].items()},
              "heldout", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.get("heldout", {}).items() if k in ("inside90", "r2", "rmse", "pi_halfwidth")}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth"); s.add_argument("--reps", type=int, default=5); s.add_argument("--seed", type=int, default=1); s.add_argument("--chains", type=int, default=4); s.add_argument("--n", type=int, default=2000); s.add_argument("--out", default="/tmp/synth364.json")
    f = sub.add_parser("fit"); f.add_argument("--y", required=True); f.add_argument("--out", required=True); f.add_argument("--noomega", action="store_true")
    f.add_argument("--final", action="store_true", help="train on every design + held-out mix (after the validation verdict) and save the beta draws for resolve364.py")
    f.add_argument("--models", default="full:g2,band,grad:g2,bandgrad:g2"); f.add_argument("--chains", type=int, default=8); f.add_argument("--n", type=int, default=6000)
    a = ap.parse_args()
    synth(a) if a.cmd == "synth" else fitcmd(a)
