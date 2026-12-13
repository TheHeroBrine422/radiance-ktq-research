#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""build358.py DRIVER_DIR OUT.npz (w358, INDEX #346) -- the V3 search's proposed moves with their measured outcomes, from the #183 driver's state.jsonl + assign/.

One row per submitted candidate of a move kind (pair / block / partial / solve / thompson / explore / manual) that has a stage-1 decision (decision event or
tentative event; 'stale' dropped):
  size, kind, slice, round (slice family), submit order (state.jsonl line), ref (the incumbent / pool member it was compared with at submit time),
  the search's own predicted log ratio (pred_logr), the search's z / logr / off / se, early-stopped flag, decision,
  K per trunk unit (the 336 'blk.*' weights, sorted) of the candidate and of its ref, changed non-trunk keys (head / embedding),
  KL per scored row of the ref on the candidate's scored documents, and the move's outcome on document halves A / B (even / odd position in the slice's doc list):
  log ratio (candidate / ref KL sums on common scored documents) and its delta-method z (z = (logr + off) / se, the driver's convention).
Reads only the driver's recorded state (fit / search-role slices); no judge data."""
import json, math, os, re, sys
import numpy as np

drv, out = sys.argv[1], sys.argv[2]
MOVES = ("pair", "block", "partial", "solve", "thompson", "explore", "manual")
ev = [json.loads(l) for l in open(f"{drv}/state.jsonl")]
sub, res, dec = {}, {}, {}
for i, e in enumerate(ev):
    if e["ev"] == "submit": e["_i"] = i; sub[e["tag"]] = e
    elif e["ev"] == "result": res[e["tag"]] = e["r"]
    elif e["ev"] in ("decision", "tentative") and e.get("stage") != 2 and e["tag"] not in dec: dec[e["tag"]] = e
rx = re.compile(r"-k([0-9.]+)-")
asg = {}
def assign(t):
    if t not in asg: asg[t] = json.load(open(f"{drv}/assign/{t}.json"))
    return asg[t]
def kof(o): return float(rx.search(o).group(1))
def rnd(sl):
    for p in ("s173", "s186", "s190", "s195s", "s195c"):
        if sl.startswith(p): return p
    return "other"

rows = []; units = None
for t, s in sub.items():
    if s["kind"] not in MOVES or t not in dec or dec[t].get("decision") == "stale" or t not in res or not s.get("ref"): continue
    if s["ref"] not in res or not os.path.exists(f"{drv}/assign/{t}.json") or not os.path.exists(f"{drv}/assign/{s['ref']}.json"): continue
    a, r = assign(t), assign(s["ref"])
    if units is None: units = sorted(k for k in a if k.startswith("blk."))
    other = sorted(k for k in a if not k.startswith("blk.") and a[k] != r.get(k))
    d = dec[t]; rc, rr = res[t], res[s["ref"]]
    if rc["slice"] != rr["slice"]: continue
    ca = np.array([np.nan if x is None else x for x in rc["docs"]], float); ra = np.array([np.nan if x is None else x for x in rr["docs"]], float)
    pa = np.array(rr["pos"], float); n = min(len(ca), len(ra))
    ok = ~np.isnan(ca[:n]) & ~np.isnan(ra[:n]) & (pa[:n] > 0)
    def half(m):
        m = m & ok
        if m.sum() < 5: return (np.nan, np.nan, int(m.sum()))
        b, c = ca[:n][m], ra[:n][m]; R = b.sum() / c.sum()
        se = math.sqrt(((b - R * c) ** 2).sum() * m.sum() / (m.sum() - 1)) / b.sum()
        lr = math.log(b.sum() / c.sum()); return (lr, (lr + d.get("off", 0.0)) / se, int(m.sum()))
    idx = np.arange(n); hA, hB = half(idx % 2 == 0), half(idx % 2 == 1)
    klref = float(ra[:n][ok].sum() / pa[:n][ok].sum()) if ok.any() else np.nan
    rows.append(dict(tag=t, kind=s["kind"], size=s["size"], slice=s["slice"], round=rnd(s["slice"]), order=s["_i"], ref=s["ref"], pred=s.get("pred_logr", np.nan),
                     z=d.get("z", np.nan), logr=d.get("logr", np.nan), off=d.get("off", 0.0), se=d.get("se", np.nan), early=bool(s.get("early")),
                     decision=d.get("decision") or "tentative", ndocs=int(ok.sum()), klref=klref, other=",".join(other),
                     K=[kof(a[u]) for u in units], Kref=[kof(r[u]) for u in units],
                     logrA=hA[0], zA=hA[1], nA=hA[2], logrB=hB[0], zB=hB[1], nB=hB[2], batch=f"{s['size']:g}|{s['slice']}"))
f = lambda k, dt=float: np.array([x[k] for x in rows], dt)
np.savez_compressed(out, units=np.array(units), tag=np.array([x["tag"] for x in rows]), kind=np.array([x["kind"] for x in rows]), size=f("size"),
                    slice=np.array([x["slice"] for x in rows]), round=np.array([x["round"] for x in rows]), batch=np.array([x["batch"] for x in rows]),
                    order=f("order", np.int64), ref=np.array([x["ref"] for x in rows]), pred=f("pred"), z=f("z"), logr=f("logr"), off=f("off"), se=f("se"),
                    early=f("early", bool), decision=np.array([x["decision"] for x in rows]), ndocs=f("ndocs", np.int32), klref=f("klref"),
                    other=np.array([x["other"] for x in rows]), K=np.array([x["K"] for x in rows], np.float32), Kref=np.array([x["Kref"] for x in rows], np.float32),
                    logrA=f("logrA"), zA=f("zA"), nA=f("nA", np.int32), logrB=f("logrB"), zB=f("zB"), nB=f("nB", np.int32))
print(len(rows), "moves,", len(units), "units")
