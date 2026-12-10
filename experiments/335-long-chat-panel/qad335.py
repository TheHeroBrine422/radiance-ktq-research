#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad335.py (w335) = qad323.py + P1 coverage rows: --lc-docs FILE --lc-copies N

FILE = JSON list of calib document indices (multi-turn wildchat chats of the calib qad / fit / search pools that are NOT in the train214 mix; never the verify pool: asserted from --pools).
The base data plan is untouched: the same items, the same seeded permutation (--seed) of the base items as the original arm's. N copies of every listed document are appended to the item list
(each at --cap tokens, scored rows by the golden's gen mask) and spread evenly through the first (--budgets - their rows) rows of that order, so that the up-weighted documents are ~ N x their
rows / budget of the trained rows and every one is seen (a plain shuffle of a 2.64 M-row epoch trained for 2 M rows would skip ~24 % of them). The inserted rows displace the end of the base order
(the last ~5 % of the base order is not trained). Without --lc-docs this is qad323.py unchanged (an exact reproduction of the original arm's plan)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import qad323 as X                                      # noqa: E402  (patches qad220 as w323's trainer)

Q = X.Q; D = Q.D
ARGS = [None]; CORP = [None]; LOG = [print]; DONE = [False]

_Corpus = D.Corpus


class Corpus(_Corpus):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw); CORP[0] = self


D.Corpus = Corpus
_orig_build_data = Q.build_data


def build_data(a, d, log):
    ARGS[0] = a; LOG[0] = log
    return _orig_build_data(a, d, log)


Q.build_data = build_data
_orig_plan = D.plan


def plan(items, order, V, Qlen, min_tail=128, max_steps=None, queues=None, starts=None):
    a = ARGS[0]
    if not getattr(a, "lc_docs", None) or DONE[0] or queues is not None: return _orig_plan(items, order, V, Qlen, min_tail=min_tail, max_steps=max_steps, queues=queues, starts=starts)
    DONE[0] = True; log = LOG[0]
    C = CORP[0]; assert items is C.items, "plan(): not the corpus item list"
    gi = len(C.g) - 1; g = C.g[gi]; assert g.name == "calib" and a.calib, "--lc-docs needs --calib"
    docs = json.load(open(a.lc_docs)); pl = json.load(open(a.pools))["pool"]
    assert all(pl[i] in ("qad", "fit", "search") for i in docs), "--lc-docs: only calib qad / fit / search documents (never verify)"
    assert not any(it[0] == gi and it[1] in set(docs) for it in items), "--lc-docs: a listed document is already in the base items"
    new = []
    for i in docs:
        n = min(a.cap, g.ntok(i)); nr = g.nrows(i, a.cap)
        if nr >= 16: new.append((gi, i, n, nr))
    n_base = len(items); lc_rows = sum(x[3] for x in new) * a.lc_copies
    rng = np.random.default_rng(a.seed + 335); idx = []
    for c in range(a.lc_copies):
        perm = rng.permutation(len(new)); idx += [n_base + len(new) * c + int(k) for k in perm]      # a copy's documents in a seeded order, the copies one after the other
    items.extend(new * a.lc_copies)
    budget = float(a.budgets.split(",")[0]); base = np.asarray([x for x in order if x < n_base], np.int64)
    assert len(base) == len(order), "plan(): the order holds non-base items"
    cum = np.cumsum([items[k][3] for k in base]); mpos = int(np.searchsorted(cum, budget - lc_rows, side="left")) + 1
    ins = {}
    for j, k in enumerate(idx): ins.setdefault(min(len(base), int((j + 0.5) * mpos / len(idx))), []).append(k)
    out = []
    for p in range(len(base) + 1):
        out += ins.get(p, [])
        if p < len(base): out.append(int(base[p]))
    out = np.asarray(out, np.int64); assert len(out) == len(base) + len(idx)
    cum2 = np.cumsum([items[k][3] for k in out]); lcm = np.asarray([k >= n_base for k in out]); at = int(np.searchsorted(cum2, budget, side="left")) + 1
    log(f"--lc-docs {a.lc_docs}: {len(new)} documents x {a.lc_copies} copies = {len(idx)} items, {lc_rows} rows appended after {n_base} base items; spread over the first {mpos} base items; "
        f"of the first {budget:.0f} trained rows {int(sum(items[k][3] for k in out[:at] if k >= n_base))} ({sum(items[k][3] for k in out[:at] if k >= n_base) / budget * 100:.2f} %) are the up-weighted documents, "
        f"{int(lcm[:at].sum())} of {len(idx)} items inside the budget")
    json.dump({"docs": docs, "copies": a.lc_copies, "items_added": len(idx), "rows_added": int(lc_rows), "trained_lc_rows": int(sum(items[k][3] for k in out[:at] if k >= n_base)), "budget": budget},
              open(os.path.join(a.out, "lc-plan.json"), "w"))
    return _orig_plan(items, out, V, Qlen, min_tail=min_tail, max_steps=max_steps, queues=queues, starts=starts)


D.plan = plan
_orig_parser = Q.parser


def parser():
    ap = _orig_parser()
    ap.add_argument("--lc-docs", default=None, help="w335: JSON list of calib doc indices (multi-turn wildchat, qad / fit / search, not in train214) trained as extra items")
    ap.add_argument("--lc-copies", type=int, default=2, help="w335: copies of each --lc-docs document")
    return ap


Q.parser = parser

if __name__ == "__main__":
    Q.main()
