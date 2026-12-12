#!/usr/bin/env python3
"""ana3.py (w353 item 3; VM, numpy) -- compare two gen353.py runs (same prompts / seeds, different state dtype or prefill chunk) on the positions where their contexts are identical.
  ana3.py BASE_DIR ARM_DIR LABEL [--scale KL_TO_BF16] [--json OUT]
For every (mode, document): the continuations A (base) and B (arm); d = the first index where the token ids differ (len if none); the positions 0..d (inclusive: at d both arms still share the
context) are 'aligned'. Per aligned position: top-20-restricted KL(A || B) of the arms' decode-time raw distributions (21 bins: the union of the two top-20 sets, tokens missing from one arm get
that arm's 20th logprob, plus the rest mass; clipped at 0), and for positions < d (same token) the realized-token logprob difference B - A. Document-bootstrap 90 % CIs (documents as units, 4000 draws).
Also: share of identical continuations, first-divergence index. --scale = the file's mean KL to bf16 on LC-A (the native read), for the 1 % / 5 % rule of PREREG353."""
import json, sys, os
import numpy as np


def load(d, mode):
    p = f"{d}/gen-{mode}.jsonl"
    return {r["i"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def pos_kl(ta, tb):
    """ta, tb: [[id, lp] * 20] of one position. returns KL(A||B), restricted + rest bin."""
    A = {i: l for i, l in ta}; B = {i: l for i, l in tb}
    ma, mb = min(A.values()), min(B.values()); U = set(A) | set(B)
    p = np.array([np.exp(A.get(i, ma)) for i in U]); q = np.array([np.exp(B.get(i, mb)) for i in U])
    ra, rb = max(1.0 - p.sum(), 1e-12), max(1.0 - q.sum(), 1e-12)
    return max(float((p * (np.log(p) - np.log(q))).sum() + ra * np.log(ra / rb)), 0.0)


def compare(A, B):
    docs = []
    for i in sorted(set(A) & set(B)):
        a, b = A[i], B[i]; ia, ib = a["ids"], b["ids"]; n = min(len(ia), len(ib)); d = n
        for t in range(n):
            if ia[t] != ib[t]: d = t; break
        last = min(d, n - 1)
        kl = [pos_kl(a["top"][t], b["top"][t]) for t in range(last + 1) if a["top"][t] and b["top"][t]]
        dl = [b["lp"][t] - a["lp"][t] for t in range(min(d, n))]
        docs.append({"i": i, "n_a": len(ia), "n_b": len(ib), "div": d if d < n or len(ia) != len(ib) else None, "pos": len(kl), "kl_sum": float(sum(kl)), "kl_max": float(max(kl) if kl else 0),
                     "dlp_n": len(dl), "dlp_sum": float(sum(dl)), "dlp_sq": float(sum(x * x for x in dl)), "identical": (ia == ib)})
    return docs


def boot(docs, key, den, rng, B=4000):
    s = np.array([d[key] for d in docs]); n = np.array([d[den] for d in docs], float); idx = rng.integers(0, len(docs), (B, len(docs)))
    r = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(s.sum() / max(n.sum(), 1)), [float(np.percentile(r, 5)), float(np.percentile(r, 95))]


def summarize(base, arm, label, scale=None):
    rng = np.random.default_rng(353); out = {"label": label}
    for mode in ("greedy", "sample"):
        A, B = load(base, mode), load(arm, mode)
        if not A or not B: continue
        docs = compare(A, B)
        k, kci = boot(docs, "kl_sum", "pos", rng); m, mci = boot(docs, "dlp_sum", "dlp_n", rng)
        divs = [d["div"] for d in docs if d["div"] is not None]
        o = {"docs": len(docs), "aligned_positions": int(sum(d["pos"] for d in docs)), "identical_continuations": int(sum(d["identical"] for d in docs)),
             "diverged_docs": len(divs), "first_div_median": float(np.median(divs)) if divs else None, "first_div_list": sorted(divs),
             "mean_aligned_kl": k, "kl_ci90": kci, "mean_dlogp_realized": m, "dlogp_ci90": mci,
             "rms_dlogp": float(np.sqrt(sum(d["dlp_sq"] for d in docs) / max(sum(d["dlp_n"] for d in docs), 1))), "max_pos_kl": max(d["kl_max"] for d in docs),
             "generated_tokens_base": int(sum(d["n_a"] for d in docs)), "per_doc_kl": [{"i": d["i"], "kl": d["kl_sum"] / max(d["pos"], 1), "pos": d["pos"]} for d in docs]}
        if scale: o["kl_over_scale"] = k / scale; o["kl_ci90_over_scale"] = [kci[0] / scale, kci[1] / scale]
        out[mode] = o
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; sc = float(a[a.index("--scale") + 1]) if "--scale" in a else None
    res = summarize(a[0], a[1], a[2], sc)
    if "--json" in a: json.dump(res, open(a[a.index("--json") + 1], "w"), indent=1)
    for mode in ("greedy", "sample"):
        if mode in res:
            o = res[mode]; print(f"{a[2]} {mode}: docs {o['docs']} aligned pos {o['aligned_positions']} identical {o['identical_continuations']}/{o['docs']} first-div median {o['first_div_median']} "
                                 f"KL(base||arm) {o['mean_aligned_kl']:.3e} [{o['kl_ci90'][0]:.2e}, {o['kl_ci90'][1]:.2e}]" + (f" = {100 * o['kl_over_scale']:.3f} % of scale" if sc else "")
                                 + f"; mean dlogp {o['mean_dlogp_realized']:+.2e} rms {o['rms_dlogp']:.2e}; max pos KL {o['max_pos_kl']:.2e}")
