#!/usr/bin/env python3
"""judge27.py DIR OUT.md (CPU) -- the jump map against DW by PREREG-JUMP.md: the typical document decides (typical.py), beside it pooled KL, top-1 agreement in points, 99th / 99.9th percentile of the per-token KL (ratio, 95 % document bootstrap), excess mass."""
import json, os, sys
import numpy as np
D, om = sys.argv[1:3]; sys.path.insert(0, os.environ.get("TYPICAL", "/workspace/radiance-ktq-research/tools/eval"))
from typical import stat  # noqa: E402
out = open(om, "w"); w = lambda s="": print(s, file=out); w("Jump map against DW, 27B, K 2.5, one encode a map\n\n| documents | typical % [95 %] | pooled % [95 %] | better | top-1 agreement, DW / jump % | change in points [95 %] | p99 of the token KL, change % [95 %] | p99.9 % [95 %] | excess mass % |\n|---|---|---|---|---|---|---|---|---|"); V = {}; T = {}
for s in ("dx", "own"):
    if not all(os.path.exists(f"{D}/rows-{a}-{s}.npz") for a in ("DW", "J")): w(f"| {s} | not read | | | | | | | |"); continue
    a, b = (dict(np.load(f"{D}/rows-{x}-{s}.npz", allow_pickle=True)) for x in ("J", "DW")); assert (a["doc"] == b["doc"]).all() and (a["id"] == b["id"]).all(); n = len(a["id"]); f = lambda v: np.bincount(a["doc"], v.astype(float), n); ka, kb, ta, tb, rw = f(a["kl"]), f(b["kl"]), f(a["top1"]), f(b["top1"]), f(np.ones(len(a["doc"]))); st = np.concatenate([[0], np.cumsum(rw).astype(int)]); assert (np.diff(a["doc"]) >= 0).all()
    for g in dict.fromkeys(a["group"].tolist()):
        i = np.nonzero(a["group"] == g)[0]; q = stat([ka[i]], [kb[i]], boots=4000 if len(i) < 200 else 1000); rng = np.random.default_rng(498); B = i[rng.integers(0, len(i), (4000, len(i)))]; ci = lambda v: np.percentile(v, [2.5, 97.5]); pb = ci(100 * (ka[B].sum(1) / kb[B].sum(1) - 1)); dt = 100 * (ta[i].sum() - tb[i].sum()) / rw[i].sum(); td = ci(100 * (ta[B] - tb[B]).sum(1) / rw[B].sum(1)); cut = lambda z, j: np.concatenate([z["kl"][st[x]:st[x + 1]] for x in j]); c = lambda j: np.percentile(cut(a, j), (99, 99.9)) / np.percentile(cut(b, j), (99, 99.9)) - 1; pt = 100 * np.array(c(i)); pc = np.percentile(100 * np.array([c(j) for j in B[:300]]), [2.5, 97.5], axis=0)
        V[g] = q; T[g] = pc[0]; w(f"| {g} ({len(i)}) | **{q['hl']:+.2f}** [{q['lo']:+.2f}, {q['hi']:+.2f}] | {q['pooled']:+.2f} [{pb[0]:+.2f}, {pb[1]:+.2f}] | {q['better']} of {q['n']} | {100 * tb[i].sum() / rw[i].sum():.2f} / {100 * ta[i].sum() / rw[i].sum():.2f} | {dt:+.2f} [{td[0]:+.2f}, {td[1]:+.2f}] | {pt[0]:+.1f} [{pc[0][0]:+.1f}, {pc[1][0]:+.1f}] | {pt[1]:+.1f} [{pc[0][1]:+.1f}, {pc[1][1]:+.1f}] | {q['excess']:.2f} |")
if "text" in V:
    q = V["text"]; win = q["hl"] <= -3 and q["hi"] < 0; block = [g for g in ("own-tools", "own-agent") if g in V and V[g]["hl"] > 5 and V[g]["lo"] > 0]; tail = [g for g in T if (T[g] > 0).any()]
    w(f"\n**By the rule: {'the full loop is worth proposing' if win else 'no loop on the 27B for now'}** (typical text document {q['hl']:+.2f} % [{q['lo']:+.2f}, {q['hi']:+.2f}]; needed: -3 % or better, interval below 0).\nTool block: {'BLOCKED by ' + ', '.join(block) if block else 'no' if 'own-tools' in V else 'packs not read'}. Tail clearly worse: {', '.join(tail) if tail else 'no'}.\nOne encode a map: about 2 % of luck is not in the intervals.")
out.close(); print(open(om).read())
