#!/usr/bin/env python3
"""allow507.py LEDGER.jsonl SLICES476.json EXCLUDE476.json OUT.json (box2, CPU, ~1 min) -- which of w476's fit documents w507 may train on.
Excluded: w476's bad set; every calib document with a judge / check / final / audit use dated 2026-12-15 or later (brief, second worker);
near-copies of those: >= 10 % of a document's 8-token shingles shared with an excluded document (shingles in > 10 of the documents
compared = templates, ignored; w476's rule).  Old "select" uses don't exclude (new model: V1 trunk, only the head trained)."""
import collections, json, sys
import numpy as np
LED, SL, EX, OUT = sys.argv[1:5]; CAL = "/data/q27/challenge/golden/calib"; SH, BOIL = 8, 10
L = [json.loads(l) for l in open(LED)]; S = json.load(open(SL)); bad = set(json.load(open(EX))["bad"])
late = {x["doc"] for x in L if x.get("role") in ("judge", "check", "final", "audit") and str(x.get("date")) >= "2026-12-15" and isinstance(x.get("doc"), int)}
m = json.load(open(f"{CAL}/kld.json"))["docs"]; tok = np.memmap(f"{CAL}/tokens.i32", np.int32, "r"); off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])])
def sh(i):
    t = np.asarray(tok[off[i]:off[i + 1]]).astype(np.uint64)
    if len(t) < SH: return {int(t.sum())}
    h = np.zeros(len(t) - SH + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(SH): h = h * np.uint64(1099511628211) + (t[j:len(t) - SH + 1 + j] + np.uint64(1469598103))
    return set(h.tolist())
fit = [x["doc"] for x in S["fit"]]; ex = sorted(late | bad); cand = [d for d in fit if d not in late and d not in bad]
Sx = {i: sh(i) for i in set(ex) | set(fit)}; cnt = collections.Counter(h for s in Sx.values() for h in s); boil = {h for h, c in cnt.items() if c > BOIL}
exs = set().union(*(Sx[i] for i in ex)) - boil; near = {}
for d in cand:
    s = Sx[d] - boil; f = len(s & exs) / max(1, len(s))
    if f >= 0.10: near[d] = round(f, 3)
keep = [d for d in cand if d not in near]; g = {x["doc"]: x["gen"] for x in S["fit"]}
o = dict(rule=__doc__.split("\n")[1:4], fit_docs=len(fit), late_or_bad=len(fit) - len(cand), near_copies=near, keep=keep, keep_rows=sum(g[d] for d in keep), fit_rows=sum(g.values()), late_docs_in_calib=len(late))
json.dump(o, open(OUT, "w"), indent=1); print({k: v for k, v in o.items() if k not in ("keep", "rule")})
