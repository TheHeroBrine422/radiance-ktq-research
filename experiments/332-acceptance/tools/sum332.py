#!/usr/bin/env python3
"""sum332.py -- w332 aggregator: per category (and all) from res/TAG/raw.jsonl; optional paired comparison against a reference tag.

  sum332.py RES_DIR TAG [TAG ...] [--ref TAG] [--json OUT] [--md]
Per category: n prompts, decode tokens, acceptance length (AL = sum decode tokens / sum decode steps, token-weighted; the server's counters) with a 90 %
document-bootstrap CI, acceptance rate (sum accepted / sum drafted from the response timings), decode tok/s (decode tokens / decode step seconds: no prefill, no HTTP),
end-to-end tok/s (completion tokens / request wall time). 'all' = pooled over the 180 prompts; 'macro' = mean of the six category ALs.
--ref: per category, per-prompt AL ratio (tag / ref, paired on prompt id), Hodges-Lehmann-free simple version: ratio of the category means with a 90 % paired bootstrap CI.
stdlib only (python3 -I).
"""
import json, os, random, sys, statistics

args = sys.argv[1:]
ref = None; out = None; md = False
if "--ref" in args:
    i = args.index("--ref"); ref = args[i + 1]; del args[i:i + 2]
if "--json" in args:
    i = args.index("--json"); out = args[i + 1]; del args[i:i + 2]
if "--md" in args:
    args.remove("--md"); md = True
RES, TAGS = args[0], args[1:]
CATS = ["code", "math", "chat", "agentic", "prose", "multilingual"]
R = random.Random(332)


def load(tag):
    rows = {}
    p = os.path.join(RES, tag, "raw.jsonl")
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            if "error" not in r and r["steps"] > 0:
                rows[r["id"]] = r
    return rows


def al(r):
    return r["decode_tokens"] / r["steps"]


def boot(rows, n=2000):
    """90 % document-bootstrap CI of the pooled AL (sum tokens / sum steps), resampling prompts"""
    ms = []
    for _ in range(n):
        k = R.choices(rows, k=len(rows))
        ms.append(sum(r["decode_tokens"] for r in k) / sum(r["steps"] for r in k))
    ms.sort()
    return ms[int(0.05 * n)], ms[int(0.95 * n)]


def agg(rows):
    st = sum(r["steps"] for r in rows); tk = sum(r["decode_tokens"] for r in rows)
    dn = sum(r["draft_n"] or 0 for r in rows); da = sum(r["draft_n_accepted"] or 0 for r in rows)
    ss = sum(r["step_s"] for r in rows); wall = sum(r["wall_s"] for r in rows); ct = sum(r["completion_tokens"] or 0 for r in rows)
    pm = [al(r) for r in rows]
    lo, hi = boot(rows) if len(rows) > 1 else (pm[0], pm[0])
    return {"n": len(rows), "tokens": tk, "steps": st, "AL": tk / st, "AL_prompt_mean": statistics.fmean(pm), "AL_ci90": [lo, hi], "accept_rate": da / dn if dn else None,
            "decode_tps": tk / ss if ss else None, "e2e_tps": ct / wall if wall else None, "errors_or_empty": 0}


res = {}
for t in TAGS:
    rows = load(t)
    res[t] = {c: agg([r for r in rows.values() if r["category"] == c]) for c in CATS if any(r["category"] == c for r in rows.values())}
    res[t]["all"] = agg(list(rows.values()))
    res[t]["macro_AL"] = statistics.fmean(res[t][c]["AL"] for c in CATS if c in res[t])
if ref:
    rr = load(ref)
    for t in TAGS:
        rows = load(t); cmp = {}
        for c in CATS + ["all"]:
            ids = [i for i in rows if i in rr and (c == "all" or rows[i]["category"] == c)]
            if len(ids) < 3:
                continue
            a = [al(rows[i]) for i in ids]; b = [al(rr[i]) for i in ids]
            pt = statistics.fmean(a) / statistics.fmean(b)
            bs = []
            for _ in range(2000):
                k = [R.randrange(len(ids)) for _ in ids]
                bs.append(statistics.fmean(a[j] for j in k) / statistics.fmean(b[j] for j in k))
            bs.sort()
            cmp[c] = {"ratio": pt, "ci90": [bs[100], bs[1899]], "n": len(ids)}
        res[t]["vs_" + ref] = cmp
if out:
    json.dump(res, open(out, "w"), indent=1)
for t in TAGS:
    print(f"\n{t}")
    print(f"{'category':13s} {'n':>3s} {'AL':>6s} {'AL 90% CI (prompts)':>20s} {'acc.rate':>8s} {'dec tok/s':>9s} {'e2e tok/s':>9s} {'tokens':>7s}" + (f"  vs {ref}" if ref else ""))
    for c in CATS + ["all"]:
        if c not in res[t]:
            continue
        x = res[t][c]
        line = f"{c:13s} {x['n']:3d} {x['AL']:6.2f} {x['AL_ci90'][0]:9.2f}..{x['AL_ci90'][1]:<8.2f} {x['accept_rate'] or 0:8.3f} {x['decode_tps'] or 0:9.1f} {x['e2e_tps'] or 0:9.1f} {x['tokens']:7.0f}"
        if ref and c in res[t].get("vs_" + ref, {}):
            v = res[t]["vs_" + ref][c]
            line += f"  x{v['ratio']:.3f} [{v['ci90'][0]:.3f}, {v['ci90'][1]:.3f}]"
        print(line)
    print(f"macro (mean of category ALs): {res[t]['macro_AL']:.3f}")
