#!/usr/bin/env python3
"""table491.py REF.npz CLS.npz READS_DIR [OLD_READS_DIR] -- KL by token class and source from the per-position reads (READS_DIR/<arm>/pos.npz), after checking
their totals against the stored evals.  Shares and differences with a 90 % per-document bootstrap."""
import json, os, sys
import numpy as np
from classify491 import CLASSES

z, c, reads = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
info = json.loads(str(c["info"]))
ARMS = [a for a in ("uniform", "snap", "probe_mix") if os.path.exists(f"{reads}/{a}/pos.npz")]
P = {a: np.load(f"{reads}/{a}/pos.npz") for a in ARMS}
if len(sys.argv) > 4:
    for a in ARMS:
        for n in ("klF", "klT"):
            new, old = (json.load(open(f"{d}/{a}/eval-{n}.json")) for d in (reads, sys.argv[4]))
            od = {d["i"]: d for d in old["docs"]}
            rel = max(abs(d["kl_sum"] - od[d["i"]]["kl_sum"]) / max(od[d["i"]]["kl_sum"], 1e-9) for d in new["docs"])
            pos = sum(float(P[a][f"kl_{d['i']}"].sum()) for d in new["docs"] if d["rows"])
            print(f"check {a} {n}: rows {new['rows']}/{old['rows']}, KL a row {new['kl_row']:.8f} stored {old['kl_row']:.8f}, max doc rel diff {rel:.1e}, pos sum / stored {pos / (old['kl_row'] * old['rows']):.7f}")

src = lambda m: {"glaive-fc-v2": "glaive", "hermes-fc": "hermes", "when2call": "when2call"}.get(m["source"]) or ("agentic" if m["source"].startswith("swe") else "chat" if m["chat"] else "plain")
rng = np.random.default_rng(491)
NC = len(CLASSES)


def per_doc(docs):
    """-> {arm: KL sum [docs, classes]}, rows [docs, classes], {arm: top-1 differs from bf16 [docs, classes]}"""
    K = {a: np.zeros((len(docs), NC)) for a in ARMS}; D = {a: np.zeros((len(docs), NC)) for a in ARMS}; N = np.zeros((len(docs), NC))
    for n, m in enumerate(docs):
        i = m["i"]; cl = c[f"cls_{i}"].astype(int); ttop = z[f"ttop_{i}"]
        assert (cl >= 0).all()
        N[n] = np.bincount(cl, minlength=NC)
        for a in ARMS:
            assert np.array_equal(P[a][f"j_{i}"], z[f"j_{i}"]), (a, i)
            K[a][n] = np.bincount(cl, P[a][f"kl_{i}"], minlength=NC)
            D[a][n] = np.bincount(cl, P[a][f"stop_{i}"] != ttop, minlength=NC)
    return K, N, D


def boot(f, n, B=4000):
    v = np.array([f(rng.integers(0, n, n)) for _ in range(B)])
    return np.percentile(v, [5, 95], axis=0)


def report(title, docs):
    if not docs: return
    K, N, D = per_doc(docs); n = len(docs); u = K[ARMS[0]]
    print(f"\n## {title}: {n} documents, {int(N.sum())} scored tokens; KL a token " + ", ".join(f"{a} {K[a].sum() / N.sum():.4f}" for a in ARMS))
    print("| class | tokens | share of tokens | share of uniform's KL [90 %] | uniform KL a token | snap | probe_mix |")
    print("|---|---|---|---|---|---|---|")
    lo, hi = boot(lambda s: u[s].sum(0) / u[s].sum(), n)
    for k, name in enumerate(CLASSES):
        if not N[:, k].sum(): continue
        row = " | ".join(f"{K[a][:, k].sum() / N[:, k].sum():.4f}" for a in ARMS)
        print(f"| {name} | {int(N[:, k].sum())} | {N[:, k].sum() / N.sum():.0%} | {u[:, k].sum() / u.sum():.0%} [{lo[k]:.0%}, {hi[k]:.0%}] | {row} |")
    for a, b in (("probe_mix", "snap"), ("uniform", "snap")):
        if a not in K or b not in K: continue
        d = K[a] - K[b]; base = K[b].sum()
        lo, hi = boot(lambda s: d[s].sum(0) / K[b][s].sum(), n); tl, th = boot(lambda s: d[s].sum() / K[b][s].sum(), n)
        print(f"{a} - {b}, % of {b}'s total KL: total {d.sum() / base:+.1%} [{tl:+.1%}, {th:+.1%}]; " +
              ", ".join(f"{name} {d[:, k].sum() / base:+.1%} [{lo[k]:+.1%}, {hi[k]:+.1%}]" for k, name in enumerate(CLASSES) if N[:, k].sum()))
    print("top-1 differs from bf16 | " + " | ".join(ARMS))
    for k, name in enumerate(CLASSES):
        if not N[:, k].sum(): continue
        print(f"  {name:8s} of {int(N[:, k].sum()):6d} | " + " | ".join(f"{int(D[a][:, k].sum())} ({D[a][:, k].sum() / N[:, k].sum():.1%})" for a in ARMS))


if __name__ == "__main__":
    tool = [m for m in info if src(m) in ("glaive", "hermes", "when2call")]
    report("all tool documents", tool)
    report("glaive + hermes (calls)", [m for m in tool if src(m) != "when2call"])
    for s in ("glaive", "hermes", "when2call", "agentic", "chat"): report(s, [m for m in info if src(m) == s])
    # documents needed: the spread of the per-document log ratio between two maps
    for s in ("glaive", "hermes", "when2call"):
        docs = [m for m in info if src(m) == s]; K, N, _ = per_doc(docs)
        for a, b in (("probe_mix", "snap"), ("uniform", "snap")):
            if a in K and b in K:
                x, y = K[a].sum(1), K[b].sum(1); r = np.log(x / y)
                pooled = (x - x.sum() / y.sum() * y) / (x.sum() / len(x))             # delta-method influence of log(sum x / sum y)
                print(f"spread {s} {a}/{b}: sd of per-doc log ratio {r.std(ddof=1):.3f}; pooled-ratio influence sd {pooled.std(ddof=1):.3f}")
