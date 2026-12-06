#!/usr/bin/env python3
"""w296 sum293.py RESDIR [PATTERN] [--json OUT] -- one line per bench61 row (res/TAG.jsonl; tags b-BUILD-FILE-tpN-dfX-PASS): medians of
the timed runs (warm-ups dropped) of every unit:
  pf2k / pf8k   prefill tok/s (prompt tokens / server ttft)
  d0            batch-1 decode at ctx 0: server ms a decode step, client tok/s, tokens a step (> 1 with DFlash2)
  b4            4 concurrent streams: server ms a decode step, aggregate tok/s, tokens a step
Then, per (file, tp, df, build), the mean over passes A / B, and TP2 / TP1 and build / base ratios of the step times."""
import glob, json, os, re, statistics, sys

R = sys.argv[1]
pat = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "b-*"
jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
med = statistics.median
rows = {}
for f in sorted(glob.glob(os.path.join(R, pat + ".jsonl"))):
    tag = os.path.basename(f)[:-6]
    m = re.match(r"b-(\w+)-(q\w+)-tp(\d)-df(on|off)-(\w+)$", tag)
    if not m: continue
    u = {}
    for line in open(f):
        j = json.loads(line)
        if j.get("warmup"): continue
        k = j["kind"]
        if k == "prefill": key = "pf" + j["ctx"]
        elif k == "decode": key = "d" + j["ctx"]
        elif k == "batch": key = "b%d" % j["batch"]
        else: continue
        u.setdefault(key, []).append(j)
    r = {}
    for key, js in u.items():
        if key.startswith("pf"):
            r[key] = med([j["prefill_tok_s"] for j in js])
        elif key.startswith("d"):
            r[key] = [med([j["srv_ms_per_decode_step"] for j in js]), med([j["client_tok_s"] for j in js]),
                      med([j["srv_tokens_per_decode_step"] for j in js])]
        else:
            r[key] = [med([j["srv_ms_per_decode_step"] for j in js]), med([j.get("aggregate_tok_s") or j.get("agg_tok_s") or 0 for j in js]),
                      med([j["srv_tokens_per_decode_step"] for j in js])]
    rows[tag] = (m.groups(), r)

def fmt(r):
    s = []
    for k in ("pf2k", "pf8k"):
        if k in r: s.append(f"{k} {r[k]:.0f}")
    for k in ("d0", "b4"):
        if k in r: s.append(f"{k} {r[k][0]:.2f} ms {r[k][1]:.1f} t/s x{r[k][2]:.2f}")
    return " | ".join(s)

for tag, (g, r) in rows.items():
    print(f"{tag:34s} {fmt(r)}")

agg = {}
for tag, (g, r) in rows.items():
    b, q, tp, df, p = g
    a = agg.setdefault((q, df, tp, b), {})
    for k, v in r.items():
        a.setdefault(k, []).append(v)
mean = lambda xs: sum(xs) / len(xs)
summ = {}
for key, a in agg.items():
    s = {}
    for k, vs in a.items():
        s[k] = mean(vs) if not isinstance(vs[0], list) else [mean([v[i] for v in vs]) for i in range(3)]
        s[k + "_n"] = len(vs)
    summ[key] = s
print("\nmeans over passes; TP2 / TP1 step (same build) and build / base step (same tp)")
for (q, df, tp, b), s in sorted(summ.items()):
    line = f"{q:4s} df{df:3s} tp{tp} {b:8s}"
    for k in ("pf2k", "pf8k"):
        if k in s:
            line += f" {k} {s[k]:.0f}"
            o = summ.get((q, df, "1", b))
            if tp != "1" and o and k in o: line += f" (x{s[k] / o[k]:.3f} vs tp1)"
            o = summ.get((q, df, tp, "base"))
            if b != "base" and o and k in o: line += f" (x{s[k] / o[k]:.3f} vs base)"
    for k in ("d0", "b4"):
        if k in s:
            line += f" {k} {s[k][0]:.2f}ms {s[k][1]:.1f}t/s x{s[k][2]:.2f} n{s[k + '_n']}"
            o = summ.get((q, df, "1", b))
            if tp != "1" and o and k in o: line += f" (x{s[k][0] / o[k][0]:.3f} vs tp1)"
            o = summ.get((q, df, tp, "base"))
            if b != "base" and o and k in o: line += f" (x{s[k][0] / o[k][0]:.3f} vs base)"
    print(line)
if jout:
    json.dump({"rows": {t: {"g": g, "r": r} for t, (g, r) in rows.items()},
               "mean": {"|".join(k): v for k, v in summ.items()}}, open(jout, "w"), indent=1)
