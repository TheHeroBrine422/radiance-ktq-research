#!/usr/bin/env python3
"""w296 pairsum.py RESDIR PREFIX A B [PAIR...] -- interleaved A/B pairs of bench61 rows res/PREFIX-{A,B}-<file>-<pair>.jsonl: per pair and
unit (decode / batch server ms a step, prefill tok/s) the B / A ratio, then the mean over the pairs and the min / max. Pairs are the
tag suffixes after `<file>-` (e.g. q2-tp1-A1); every suffix present for both builds is used."""
import glob, json, os, re, statistics as st, sys

R, P, A, B = sys.argv[1:5]


def units(f):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    out = {}
    for kind in ("decode", "batch", "prefill"):
        for key in sorted({(r.get("ctx"), r.get("batch")) for r in rows if r.get("kind") == kind}, key=str):
            v = [r for r in rows if r.get("kind") == kind and (r.get("ctx"), r.get("batch")) == key and not r.get("warmup")]
            if kind == "prefill":
                x = [r.get("prefill_tok_s") or r.get("srv_prefill_tok_s") for r in v]
                name = f"prefill{key[0]}"
            else:
                x = [r.get("srv_ms_per_decode_step") for r in v]
                name = f"{kind}{key[0] if kind == 'decode' else key[1]}"
            x = [y for y in x if y]
            if x:
                out[name] = st.median(x)
    return out


pairs = {}
for f in sorted(glob.glob(os.path.join(R, f"{P}-{A}-*.jsonl"))):
    suf = os.path.basename(f)[len(f"{P}-{A}-"):-len(".jsonl")]
    g = os.path.join(R, f"{P}-{B}-{suf}.jsonl")
    if os.path.exists(g):
        pairs[suf] = (units(f), units(g))
groups = {}
for suf, (ua, ub) in pairs.items():
    grp = re.sub(r"-[AB]?\d+$", "", suf)
    for u in ua:
        if u in ub:
            # prefill: tok/s, B / A > 1 = faster; decode / batch: ms, B / A < 1 = faster
            groups.setdefault((grp, u), []).append((suf, ua[u], ub[u], ub[u] / ua[u]))
for (grp, u), v in sorted(groups.items()):
    rs = [x[3] for x in v]
    det = "; ".join(f"{s}: {a:.2f} -> {b:.2f} ({r:.4f})" for s, a, b, r in v)
    print(f"{grp} {u}: {len(v)} pairs, {B}/{A} mean {st.mean(rs):.4f} [{min(rs):.4f}, {max(rs):.4f}] | {det}")
