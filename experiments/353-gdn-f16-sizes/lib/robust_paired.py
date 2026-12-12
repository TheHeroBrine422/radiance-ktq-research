#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""robust_paired.py -- robust paired per-document comparison of two KL reads (arm B vs arm A) on the same documents (#274).

Input per document: a_i, b_i = KL sums over the scored (gen-masked) rows, n_i = scored rows (same documents in both arms).
Statistics are on the log scale, theta = log(B / A): `rom` (ratio of means = sum b / sum a, the old paired.py / abreport.py
statistic) and the document-ratio estimators `gm` (geometric mean of r_i = b_i / a_i), `med`, `hl` (Hodges-Lehmann: median of the
Walsh averages of log r_i), `trim10`, `wins10`, `*_row` (weighted by scored rows n_i) and `rom_wo2` (rom without the 2 documents
of largest |b - a|). Resampling is over documents (percentile bootstrap, paired: the same documents in both arms).

Also `guard`: the number of documents with r_i above 1.5 / 2 (blow-ups) and below 1 / 1.5 / 1 / 2 (big gains), the share of
sum |b - a| carried by the single largest document, and the rom estimate without the top-2 documents.

Usage as a library: compare(a, b, n) -> dict; decide(a, b, n) -> the acceptance read (HL + tail guard); docs_needed(a, b, n, delta);
CLI: robust_paired.py GOLDEN A.f32 B.f32 (paired.py's inputs). Rationale and evidence: experiments/274-estimators/README.md."""
import json, sys
import numpy as np

ESTIMATORS = ("rom", "gm", "gm_row", "med", "med_row", "hl", "trim10", "wins10", "wins10_row", "rom_wo2")
_TRIU = {}


def _walsh_index(m):
    if m not in _TRIU: _TRIU[m] = np.triu_indices(m)
    return _TRIU[m]


def _wmedian(L, W):
    """weighted median along the last axis (lower weighted median)."""
    o = np.argsort(L, axis=-1); Ls = np.take_along_axis(L, o, -1); cw = np.cumsum(np.take_along_axis(W, o, -1), -1)
    k = (cw < 0.5 * cw[..., -1:]).sum(-1)
    return np.take_along_axis(Ls, k[..., None], -1)[..., 0]


def estimate(name, A, B, N):
    """log(B/A) estimate by `name` along the last axis; A, B, N are float arrays of shape (..., docs)."""
    A, B, N = np.asarray(A, float), np.asarray(B, float), np.asarray(N, float)
    m = A.shape[-1]
    if name == "rom": return np.log(B.sum(-1) / A.sum(-1))
    if name == "rom_wo2":
        k = np.argpartition(-np.abs(B - A), 1, axis=-1)[..., :2]; keep = np.ones(A.shape, bool)
        np.put_along_axis(keep, k, False, -1)
        return np.log((B * keep).sum(-1) / (A * keep).sum(-1))
    L = np.log(B / A)
    if name == "gm": return L.mean(-1)
    if name == "gm_row": return (N * L).sum(-1) / N.sum(-1)
    if name == "med": return np.median(L, -1)
    if name == "med_row": return _wmedian(L, N)
    if name in ("trim10", "wins10", "wins10_row"):
        k = int(0.1 * m); S = np.sort(L, -1)
        if name == "trim10": return S[..., k:m - k].mean(-1)
        lo, hi = S[..., k:k + 1], S[..., m - 1 - k:m - k]
        C = np.clip(L, lo, hi)
        return C.mean(-1) if name == "wins10" else (N * C).sum(-1) / N.sum(-1)
    if name == "hl":
        i, j = _walsh_index(m)
        if L.ndim == 1: return np.median((L[i] + L[j]) / 2)
        return np.array([np.median((r[i] + r[j]) / 2) for r in L.reshape(-1, m)]).reshape(L.shape[:-1])
    raise ValueError(name)


def bootstrap(name, a, b, n, reps=2000, seed=0, chunk=200):
    """reps resampled estimates (log scale), documents drawn with replacement (paired)."""
    rng = np.random.default_rng(seed); m = len(a); out = []
    for s in range(0, reps, chunk):
        idx = rng.integers(0, m, (min(chunk, reps - s), m))
        out.append(estimate(name, a[idx], b[idx], n[idx]))
    return np.concatenate(out)


def guard(a, b):
    r = b / a; d = np.abs(b - a)
    return {"docs": int(len(r)), "blow_gt1.5": int((r > 1.5).sum()), "blow_gt2": int((r > 2).sum()),
            "gain_lt1/1.5": int((r < 1 / 1.5).sum()), "gain_lt1/2": int((r < 0.5).sum()),
            "top_doc_share_of_abs_delta": float(d.max() / d.sum()), "worse_docs": int((b > a).sum()), "better_docs": int((b < a).sum())}


def compare(a, b, n=None, estimator="hl", level=0.90, reps=2000, seed=0):
    """Paired comparison B vs A. Returns the ratio (B / A) by `estimator` with a percentile document-bootstrap CI at `level`,
    the ratio of means for reference, and the guard counts."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = np.ones_like(a) if n is None else np.asarray(n, float)
    ok = (a > 0) & (b > 0) & (n > 0); a, b, n = a[ok], b[ok], n[ok]
    bs = bootstrap(estimator, a, b, n, reps, seed); lo, hi = np.percentile(bs, [50 * (1 - level), 100 - 50 * (1 - level)])
    return {"estimator": estimator, "ratio": float(np.exp(estimate(estimator, a, b, n))), "ci": [float(np.exp(lo)), float(np.exp(hi))], "level": level,
            "se_log": float(bs.std()), "ratio_of_means": float(b.sum() / a.sum()), "guard": guard(a, b)}


def tail_guard(a, b, blow=1.5, blow2=2.0, mass=0.005, rate=0.01):
    """True when the blow-up documents are too many or carry too much KL mass to adopt on the typical-document statistic alone.
    Fires if any of: excess mass T = sum max(0, b_i - blow * a_i) / sum a_i > `mass`; more than one document with r_i > blow2;
    more than max(2, ceil(rate * n)) documents with r_i > blow. Returns (fired, details)."""
    a, b = np.asarray(a, float), np.asarray(b, float); r = b / a; m = len(a)
    T = float(np.maximum(0, b - blow * a).sum() / a.sum()); c1, c2 = int((r > blow).sum()), int((r > blow2).sum())
    reasons = [x for x, hit in ((f"excess mass beyond {blow}x = {100 * T:.2f} % > {100 * mass:.1f} %", T > mass),
                                (f"{c2} documents above {blow2}x (> 1)", c2 > 1),
                                (f"{c1} documents above {blow}x (> {max(2, int(np.ceil(rate * m)))})", c1 > max(2, int(np.ceil(rate * m))))) if hit]
    return bool(reasons), {"excess_mass": T, "docs_above_blow": c1, "docs_above_blow2": c2, "reasons": reasons}


def decide(a, b, n=None, margin=0.0, level=0.90, reps=2000, seed=0, **guard_kw):
    """The #274 acceptance read for 'B improves on A': HL ratio with a document-bootstrap CI (one-sided at (1 + level) / 2) + the tail guard.
    verdict: 'adopt' (CI upper < 1 - margin), 'reject' (CI lower > 1), else 'inconclusive'; `decision` = 'adopt' only if the verdict is
    adopt and the guard did not fire (then 'adopt-but-guard': look at the listed documents before relying on it). `estimands_disagree` is
    informational: the ratio of means (KL mass, dominated by a few documents) and the typical document point to opposite sides of 1 by more than 2 %."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = np.ones_like(a) if n is None else np.asarray(n, float)
    ok = (a > 0) & (b > 0) & (n > 0); a, b, n = a[ok], b[ok], n[ok]
    c = compare(a, b, n, "hl", level, reps, seed); fired, g = tail_guard(a, b, **guard_kw)
    verdict = "adopt" if c["ci"][1] < 1 - margin else ("reject" if c["ci"][0] > 1 else "inconclusive")
    decision = "adopt-but-guard" if (verdict == "adopt" and fired) else verdict
    gap = float(np.log(c["ratio_of_means"]) - np.log(c["ratio"]))      # ratio of means vs typical document, log scale
    disagree = bool(abs(gap) > 0.02 and (np.log(c["ratio_of_means"]) < 0) != (np.log(c["ratio"]) < 0))
    return {"estimands_disagree": disagree, "rom_minus_hl_log": gap, "verdict": verdict, "decision": decision, "hl_ratio": c["ratio"], "hl_ci": c["ci"], "ratio_of_means": c["ratio_of_means"],
            "docs": int(len(a)), "guard_fired": fired, "guard": g, "docs_better": int((b < a).sum()), "docs_worse": int((b > a).sum())}


def docs_needed(a, b, n=None, delta=0.015, power=0.8, alpha=0.05, reps=1000, seed=0):
    """Documents of this pair's kind needed to detect a true HL improvement of `delta` (e.g. 0.015) at the given one-sided alpha and power:
    ((z_alpha + z_power) * sigma / delta)^2, sigma = bootstrap SE of the HL log ratio * sqrt(n) on the pair's documents."""
    from statistics import NormalDist
    a, b = np.asarray(a, float), np.asarray(b, float); n = np.ones_like(a) if n is None else np.asarray(n, float)
    ok = (a > 0) & (b > 0) & (n > 0); a, b, n = a[ok], b[ok], n[ok]
    sigma = float(bootstrap("hl", a, b, n, reps, seed).std() * np.sqrt(len(a))); z = NormalDist().inv_cdf
    return float(((z(1 - alpha) + z(power)) * sigma / delta) ** 2)


def main():
    g, fa, fb = sys.argv[1:4]
    m = json.load(open(f"{g}/kld.json")); gen = np.fromfile(f"{g}/gen.u8", np.uint8).astype(bool)
    A = np.fromfile(fa, np.float32).reshape(-1, 4)[:, 0].astype(np.float64); B = np.fromfile(fb, np.float32).reshape(-1, 4)[:, 0].astype(np.float64)
    sa, sb, n = [], [], []
    for d in m["docs"]:
        s = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); mk = gen[s]
        sa.append(A[s][mk].sum()); sb.append(B[s][mk].sum()); n.append(mk.sum())
    sa, sb, n = np.array(sa), np.array(sb), np.array(n)
    print(json.dumps({"compare": compare(sa, sb, n), "decide": decide(sa, sb, n)}))


if __name__ == "__main__":
    main()
