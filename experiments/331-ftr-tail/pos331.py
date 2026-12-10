#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""pos331.py DIR -- where inside the psp blow-up documents the extra KL sits (jc228 reads of w308 / w315 on dad1; per-row KL = .rows col 0).
DIR holds the jc228 golden's kld.json, gen.u8, rows.f32 (teacher nll, entropy, tail) and the reads base250 (shipped 2.50), w308-C (psp seed 0),
w308-S1 (plain seed 1), w315-Cs1 (psp seed 1), w308-C0, w308-B. Scored rows only (gen mask). Prints a markdown report; per-document lines only for
public sources (agent traces stay aggregated: privacy rule)."""
import json, sys
import numpy as np

D = sys.argv[1]
m = json.load(open(f"{D}/kld.json")); gen = np.fromfile(f"{D}/gen.u8", np.uint8).astype(bool)
T = np.fromfile(f"{D}/rows.f32", np.float32).reshape(-1, 3)
RD = {k: np.fromfile(f"{D}/{k}.json.rows", np.float32).reshape(-1, 4)[:, 0].astype(np.float64) for k in ("base250", "w308-C", "w308-S1", "w315-Cs1", "w308-C0", "w308-B")}
PRIVATE = ("agent-trace", "pi-")

docs = []
for k, d in enumerate(m["docs"]):
    s = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); mk = gen[s]
    pos = np.arange(d["score_from"], d["tokens"] - 1)[mk]
    if mk.sum() == 0: continue
    seg = np.concatenate([[0], np.cumsum(np.diff(pos) > 1)])            # scored turn index (contiguous gen runs)
    docs.append({"k": k, "src": d["source"], "pos": pos, "seg": seg, "nll": T[s, 0][mk], "ent": T[s, 1][mk], **{n: v[s][mk] for n, v in RD.items()}})

def ratio(d, a, b): return d[b].sum() / d[a].sum()

PAIRS = [("base250", "w308-C"), ("w308-S1", "w315-Cs1"), ("base250", "w308-S1"), ("base250", "w315-Cs1"), ("w308-C", "w315-Cs1")]
print("# pos331: psp blow-up documents on jc228\n")
print(f"{len(docs)} documents with scored rows\n")
src = sorted({d["src"] for d in docs})
print("## per source: docs, docs > 1.5x worse per pair (a -> b)\n")
print("| source | docs | " + " | ".join(f"{a}->{b}" for a, b in PAIRS) + " |\n|---|---|" + "---|" * len(PAIRS))
bad = {}
for s_ in src:
    ds = [d for d in docs if d["src"] == s_]
    cells = []
    for a, b in PAIRS:
        n = sum(ratio(d, a, b) > 1.5 for d in ds); cells.append(str(n))
        if n: bad.setdefault((a, b), []).extend([d for d in ds if ratio(d, a, b) > 1.5])
    if s_.startswith(PRIVATE): continue
    if any(c != "0" for c in cells) or s_.startswith("wildchat"): print(f"| {s_} | {len(ds)} | " + " | ".join(cells) + " |")
print("\n(agent-trace / pi sources omitted from this table: privacy rule)\n")
# recurrence: same docs bad in C vs base and Cs1 vs S1 (two psp seeds, each vs its own plain seed)
b1 = {d["k"] for d in docs if ratio(d, "base250", "w308-C") > 1.4}; b2 = {d["k"] for d in docs if ratio(d, "w308-S1", "w315-Cs1") > 1.4}
n1 = {d["k"] for d in docs if ratio(d, "base250", "w308-S1") > 1.4}
print(f"- docs > 1.4x: C vs base {len(b1)}, Cs1 vs S1 {len(b2)}, overlap {len(b1 & b2)}; plain seed S1 vs base {len(n1)}, overlap with C-vs-base {len(n1 & b1)}")
lc = np.array([np.log(ratio(d, "base250", "w308-C")) for d in docs]); ls = np.array([np.log(ratio(d, "w308-S1", "w315-Cs1")) for d in docs])
ln = np.array([np.log(ratio(d, "base250", "w308-S1")) for d in docs])
from scipy.stats import spearmanr
print(f"- Spearman(log C/base, log Cs1/S1) = {spearmanr(lc, ls)[0]:.3f} (psp effect recurrence across seeds); Spearman(log C/base, log S1/base) = {spearmanr(lc, ln)[0]:.3f}")
wc = [d for d in docs if d["src"].startswith("wildchat")]
lcw = np.array([np.log(ratio(d, "base250", "w308-C")) for d in wc]); lsw = np.array([np.log(ratio(d, "w308-S1", "w315-Cs1")) for d in wc]); lnw = np.array([np.log(ratio(d, "base250", "w308-S1")) for d in wc])
print(f"- wildchat ({len(wc)} docs): mean log r C/base {lcw.mean():+.3f}, Cs1/S1 {lsw.mean():+.3f}, S1/base {lnw.mean():+.3f}; Spearman C/base vs Cs1/S1 {spearmanr(lcw, lsw)[0]:.3f}\n")

# where inside: pool the bad docs of the two psp-vs-own-seed pairs
def where(sel, a, b, title):
    print(f"### {title}: {len(sel)} docs\n")
    P = np.concatenate([d["pos"] for d in sel]); S = np.concatenate([d["seg"] for d in sel]); E = np.concatenate([d["ent"] for d in sel])
    NL = np.concatenate([d["nll"] for d in sel]); A = np.concatenate([d[a] for d in sel]); B = np.concatenate([d[b] for d in sel])
    dl = B - A; tot = dl.sum()
    print(f"- KL {A.sum():.1f} -> {B.sum():.1f} nats over {len(A)} rows (x{B.sum() / A.sum():.3f}); top 1 % of rows by delta carry {100 * np.sort(dl)[::-1][:max(1, len(dl) // 100)].sum() / tot:.0f} % of the net increase, top 0.1 % {100 * np.sort(dl)[::-1][:max(1, len(dl) // 1000)].sum() / tot:.0f} %")
    print(f"- rows with KL_b > 5 nats: {(B > 5).sum()} (base side {(A > 5).sum()}); their share of the net increase {100 * dl[(B > 5) | (A > 5)].sum() / tot:.0f} %")
    for nm, X, edges in (("token position", P, [0, 512, 2048, 4096, 8192, 1 << 20]), ("scored turn index", S, [0, 1, 2, 4, 8, 1 << 20]),
                         ("teacher entropy (nats)", E, [0, 0.1, 0.5, 1, 2, 99]), ("teacher NLL of the written token", NL, [0, 0.1, 0.5, 1, 3, 99])):
        print(f"\n| {nm} | rows | share of rows | KL a / row | KL b / row | b / a | share of net increase |\n|---|---|---|---|---|---|---|")
        for lo, hi in zip(edges[:-1], edges[1:]):
            q = (X >= lo) & (X < hi)
            if q.sum() == 0: continue
            print(f"| [{lo}, {hi}) | {q.sum()} | {100 * q.mean():.0f} % | {A[q].mean():.4f} | {B[q].mean():.4f} | {B[q].sum() / A[q].sum():.3f} | {100 * dl[q].sum() / tot:.0f} % |")
    print()

for a, b in (("base250", "w308-C"), ("w308-S1", "w315-Cs1")):
    sel = [d for d in docs if ratio(d, a, b) > 1.4]
    where(sel, a, b, f"psp blow-ups {a} -> {b} (docs > 1.4x)")
    print("| doc (jc228 index) | source | scored rows | turns | KL a / row | ratio | mean teacher entropy | mean teacher NLL |\n|---|---|---|---|---|---|---|---|")
    for d in sorted(sel, key=lambda d: -ratio(d, a, b)):
        if d["src"].startswith(PRIVATE): continue
        print(f"| {d['k']} | {d['src']} | {len(d['pos'])} | {d['seg'][-1] + 1} | {d[a].mean():.4f} | {ratio(d, a, b):.3f} | {d['ent'].mean():.3f} | {d['nll'].mean():.3f} |")
    print(f"\n(agent-trace / pi documents among them: {sum(d['src'].startswith(PRIVATE) for d in sel)}, aggregated only)\n")
where([d for d in docs if ratio(d, "base250", "w308-S1") > 1.4], "base250", "w308-S1", "plain seed-1 re-encode blow-ups base250 -> w308-S1 (noise reference)")
