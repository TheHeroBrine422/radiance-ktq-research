#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana437.py READS_DIR [--out PREFIX] (w437, INDEX #423) -- paired comparisons of the w437 reads (READS_DIR/<name>/eval-<set>.json, qad323 per-document
kl_sum / rows on the scored positions only).

pair(A, B, set): the same documents in both reads; pooled ratio = sum KL_B / sum KL_A (= ratio of means over scored rows) with a 90 % per-document bootstrap
CI (paired: one resample of documents for both, 4,000 resamples, seed 0); mean and sd of the per-document log ratio ln(kl_B / kl_A) (documents with
rows > 0), its SE (sd / sqrt n) and HL (Hodges-Lehmann: median of the Walsh averages); better / worse document counts.
Tables: whole-model seeds vs each other (lottery size), the same-seed repeat, block swaps (s0 with layers of block b from s1 / s2: delta vs s0, the sum of
the eight deltas vs the whole s1 - s0 delta = additivity, the split-half agreement of the block deltas), and every other read vs s0."""
import argparse, itertools, json, os, re
import numpy as np


def load(rd, name, st):
    f = f"{rd}/{name}/eval-{st}.json"
    if not os.path.exists(f): return None
    r = json.load(open(f))
    return {d["i"]: (d["kl_sum"], d["rows"]) for d in r["docs"] if d["rows"] > 0}


def hl(x):
    x = np.asarray(x); n = len(x)
    if n > 600: x = np.random.default_rng(1).choice(x, 600, replace=False); n = 600
    i, j = np.triu_indices(n)
    return float(np.median((x[i] + x[j]) / 2))


def pair(A, B, boot=4000):
    ids = sorted(set(A) & set(B)); a = np.array([A[i][0] for i in ids]); b = np.array([B[i][0] for i in ids]); n = np.array([A[i][1] for i in ids])
    assert all(A[i][1] == B[i][1] for i in ids), "row counts differ between reads"
    rng = np.random.default_rng(0); bs = np.empty(boot)
    for k in range(boot):
        s = rng.integers(0, len(ids), len(ids)); bs[k] = b[s].sum() / a[s].sum()
    lr = np.log(b / a)
    x = int(np.argmax(np.abs(b - a)))                                    # the document with the largest absolute KL change (the pooled ratio without it)
    keep = np.arange(len(ids)) != x
    return {"ratio_drop1": float(b[keep].sum() / a[keep].sum()), "drop1_doc": int(ids[x]), "lr_sd_robust": float(1.4826 * np.median(np.abs(lr - np.median(lr)))),
            "docs": len(ids), "rows": int(n.sum()), "kl_a": float(a.sum() / n.sum()), "kl_b": float(b.sum() / n.sum()), "ratio": float(b.sum() / a.sum()),
            "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))], "mlr": float(lr.mean()), "mlr_se": float(lr.std(ddof=1) / np.sqrt(len(lr))),
            "lr_sd": float(lr.std(ddof=1)), "hl": float(np.exp(hl(lr))), "better": int((lr < 0).sum()), "worse": int((lr > 0).sum()), "_lr": lr, "_ids": ids}


def fmt(p):
    return (f"{p['ratio']:.4f} [{p['ci90'][0]:.4f}, {p['ci90'][1]:.4f}] | HL {p['hl']:.4f} | mean ln {100 * p['mlr']:+.2f} ± {100 * p['mlr_se']:.2f} % | "
            f"sd ln {100 * p['lr_sd']:.1f} % (robust {100 * p['lr_sd_robust']:.1f} %) | {p['better']} / {p['worse']} | without doc {p['drop1_doc']} {p['ratio_drop1']:.4f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("reads"); ap.add_argument("--out", default=None); a = ap.parse_args()
    rd = a.reads; names = sorted(n for n in os.listdir(rd) if os.path.isdir(f"{rd}/{n}"))
    md, js = [], {}
    for st in ("fit437", "held437"):
        R = {n: load(rd, n, st) for n in names}; R = {n: r for n, r in R.items() if r}
        if not R: continue
        md.append(f"\n## {st}\n\nabsolute KL (nats / scored row): " + ", ".join(f"{n} {sum(v[0] for v in r.values()) / sum(v[1] for v in r.values()):.5f}" for n, r in R.items()))
        whole = [n for n in ("s0", "s1", "s2", "s3", "s0r") if n in R]
        md.append("\n### whole-model reads, B vs A (pooled ratio [90 % CI] | HL | mean ln ratio ± SE | per-doc sd of ln ratio | better / worse docs)\n")
        for x, y in itertools.combinations(whole, 2):
            p = pair(R[x], R[y]); md.append(f"- {y} / {x}: {fmt(p)}"); js[f"{st}:{y}/{x}"] = {k: v for k, v in p.items() if not k.startswith("_")}
        if "shipped" in R:
            for x in whole:
                p = pair(R["shipped"], R[x]); md.append(f"- {x} / shipped (C9 + swj, encoder seeds of the release): {fmt(p)}")
                js[f"{st}:{x}/shipped"] = {k: v for k, v in p.items() if not k.startswith("_")}
        for src in ("s1", "s2"):
            bl = [f"s0b{b}{src}" for b in range(8)]
            if "s0" not in R or not any(b in R for b in bl): continue
            md.append(f"\n### block swaps: s0 with layers 8b..8b+7 from {src} (delta = pooled KL change vs s0, % of s0's KL)\n")
            k0 = sum(v[0] for v in R["s0"].values()); tot = 0.0; ids = sorted(R["s0"]); half = {i: (k % 2) for k, i in enumerate(ids)}
            d_h = [[], []]; mlr_sum = 0.0; drop_sum = 0.0
            for b, nm in enumerate(bl):
                if nm not in R: md.append(f"- b{b}: (not read)"); continue
                p = pair(R["s0"], R[nm]); d = sum(v[0] for v in R[nm].values()) - k0; tot += d
                hs = [sum(R[nm][i][0] - R["s0"][i][0] for i in ids if half[i] == h) / sum(R["s0"][i][0] for i in ids if half[i] == h) for h in (0, 1)]
                d_h[0].append(hs[0]); d_h[1].append(hs[1]); mlr_sum += p["mlr"]; drop_sum += p["ratio_drop1"] - 1
                md.append(f"- b{b} (L{8 * b}-{8 * b + 7}): delta {100 * d / k0:+.2f} % | halves {100 * hs[0]:+.2f} / {100 * hs[1]:+.2f} % | {fmt(p)}")
                js[f"{st}:{nm}/s0"] = {k: v for k, v in p.items() if not k.startswith("_")}
            if src in R:
                dw = sum(v[0] for v in R[src].values()) - k0
                pw = pair(R["s0"], R[src])
                md.append(f"- sum of block deltas {100 * tot / k0:+.2f} % vs whole {src} - s0 {100 * dw / k0:+.2f} % (additivity, pooled); mean ln: sum {100 * mlr_sum:+.2f} % vs whole "
                          f"{100 * pw['mlr']:+.2f} %; pooled without each swap's top doc: sum {100 * drop_sum:+.2f} %")
            if len(d_h[0]) >= 3:
                md.append(f"- split-half agreement of the block deltas (Pearson over blocks): {np.corrcoef(d_h[0], d_h[1])[0, 1]:.2f}")
        others = [n for n in R if n not in whole + ["shipped"] and not re.fullmatch(r"s0b\d(s1|s2)", n)]
        if others and "s0" in R:
            md.append("\n### other reads vs s0\n")
            for n in others:
                p = pair(R["s0"], R[n]); md.append(f"- {n} / s0: {fmt(p)}"); js[f"{st}:{n}/s0"] = {k: v for k, v in p.items() if not k.startswith("_")}
    txt = "\n".join(md)
    print(txt)
    if a.out:
        open(a.out + ".md", "w").write(txt + "\n"); json.dump(js, open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
