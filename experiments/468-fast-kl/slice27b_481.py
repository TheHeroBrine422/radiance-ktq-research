#!/usr/bin/env python3
"""slice27b_481.py OUT USES.json POOLS.json (box2, CPU): gradient documents of the 27B test, second version (more documents, w481).
Calib documents of the fit / search / qad pools whose ledger lines (USES = every w38x-w4xx use in all worktrees) are ALL statistics, encoder / probe fits or slices of the 2B loop (OK below; tools also w464-TA): never a judge, held, audit-of-27B, final or reserved slice,
not in w464's kl464B, not near-copies (>= 50 % of 8-token shingles; for tool documents without the shingles that >= 3 judge documents share) of a document of klF, klT, klQ, t27A / t27B.
(The first version, g27/, took documents "without a ledger line"; 79 of its 87 are kl464B documents, whose ledger use is named "kl464B" and fell through free481.py's w-number filter.  It must not be used.  The 2B's G has the same fault: 128 of 129.)
Text: category shares = klF's scored rows without tools / agentic; parts P1.. of ~40k tokens each, every part with all categories, so any number of finished parts is a fair sample.  Tools: every document left with >= 8 scored rows -> T1...  Cap 4096 tokens."""
import collections, glob, json, os, sys
import numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True); U = json.load(open(sys.argv[2])); pool = json.load(open(sys.argv[3]))["pool"]; CAP, PART, NP = 4096, 40000, 8
rows = [json.loads(l) for l in open("/hero/q27/challenge/corpus/calib.jsonl")]; C = "/data/q27/challenge/golden/calib"; m = json.load(open(f"{C}/kld.json"))["docs"]; off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])]); tok = np.memmap(f"{C}/tokens.i32", np.int32, "r"); gen = np.memmap(f"{C}/gen.u8", np.uint8, "r")
assert len(m) == len(rows) and len(gen) == sum(d["tokens"] - 1 - d["score_from"] for d in m)
def mask(i):                                              # per token as in slice481.py: entry j = "token j is scored" (golden row j - 1 - score_from), entry 0 = 0
    d = m[i]; g = np.zeros(d["tokens"], np.uint8); g[1 + d["score_from"]:] = gen[d["row0"]:d["row0"] + d["tokens"] - 1 - d["score_from"]]; return g
sh = lambda t: {hash(tuple(t[i:i + 8])) for i in range(max(len(t) - 7, 1))}; J = set(); S = "/hero/q27/w438/slices"; used = {int(k) for k in U if k.isdigit()}
F = json.load(open(f"{S}/kl438F.json")); FT = [i for i in F if rows[i]["category"] not in ("tools", "agentic")]; share = collections.Counter()
for i in FT: share[rows[i]["category"]] += int(mask(i).sum())
OK = {"w473-cap", "w409-swj-rows", "w436-hfit", "w436-hheld", "w437-fit", "w476-head-fit", "w479-fisher", "w464-AUD", "w475-FIT", "w475-swj", "w400-wsp-A", "w400-wsp-F", "w400-wsp-R", "w480-probe-A", "w480-probe-B", "w480-probe-C", "w480-probe-D", "w436-K", "w436-K2", "w436-K3"}
jd = set(F) | set(json.load(open(f"{S}/kl460T.json"))) | {i for i in used if any(u == "w479-klQ" for u in U[str(i)])}
DF = collections.Counter()                                # tool documents share the template and function-list boilerplate: a shingle found in >= 3 judge documents does not count for them
for i in jd: q = sh(tok[off[i]:off[i + 1]].tolist()); J |= q; DF.update(q)
from glob import glob as G
def golden(d):
    k = json.load(open(f"{d}/kld.json"))["docs"]; t = np.fromfile(f"{d}/tokens.i32", np.int32); o = 0
    for x in k: yield t[o:o + x["tokens"]].tolist(); o += x["tokens"]
tg = [d for d in G("/hero/q27/w464/gold27/t27*/golden") if os.path.exists(f"{d}/kld.json")]; assert tg; print("tool goldens for the near-copy check:", tg)
for d in tg:
    for t in golden(d): q = sh(t); J |= q; DF.update(q)
big = set(json.load(open("/hero/q27/w464/data/kl464B.json"))); free = [i for i in range(len(rows)) if pool[i] in ("fit", "search", "qad") and i not in big and i not in jd and i in used and set(U[str(i)]) <= (OK | {"w464-TA"} if rows[i]["category"] == "tools" else OK)]; drop = collections.Counter(); T = {}
for i in free:
    t, g = np.asarray(tok[off[i]:off[i + 1]][:CAP]), mask(i)[:CAP]; c = rows[i]["category"]
    if "agentic" in c or c == "long" or rows[i]["source"].startswith("agent-trace"): drop["agentic / trace"] += 1; continue
    if int(g[1:].sum()) < (8 if c == "tools" else 32): drop["few scored rows"] += 1; continue
    s = sh(t.tolist()); s = {x for x in s if DF[x] < 3} if c == "tools" else s
    if len(s & J) >= .5 * max(len(s), 1): drop["near-copy of a judge document"] += 1; continue
    T[i] = (t, g)
print("candidates", len(free), "left out:", dict(drop), "usable:", collections.Counter(rows[i]["category"] for i in T)); rng = np.random.default_rng(4827); tot = sum(share.values()); P = [[] for _ in range(NP)]
for c, w in sorted(share.items()):
    ids = [i for i in T if rows[i]["category"] == c]; ids = [ids[j] for j in rng.permutation(len(ids))]; got = np.zeros(NP); want = PART * w / tot
    for i in ids:
        n = len(T[i][0]); o = [p for p in range(NP) if got[p] < want and got[p] + n <= want * 1.4 + 500]
        if not o: continue
        p = min(o, key=lambda q: (got[q], q)); P[p].append(i); got[p] += n
    print(f"{c}: want {want:.0f} a part, got {got.astype(int).tolist()}")
tl = [i for i in T if rows[i]["category"] == "tools"]; tl = [tl[j] for j in rng.permutation(len(tl))]; parts = {f"P{p + 1}": v for p, v in enumerate(P)}; parts["T1"] = tl; man = {}
with open(f"{out}/ledger-lines.jsonl", "w") as fl:
    for n, ix in parts.items():
        rng.shuffle(ix)
        with open(f"{out}/{n}.jsonl", "w") as f:
            for i in ix:
                f.write(json.dumps({"tokens": T[i][0].tolist(), "gen": T[i][1].tolist(), "doc": i, "category": rows[i]["category"], "source": rows[i]["source"]}) + "\n")
                fl.write(json.dumps({"doc": i, "use": f"w481-27b-{n}", "role": "fit-hessian", "line": "27b", "decisions": 0, "from": 0, "to": len(T[i][0]), "date": "2026-12-23", "note": "w481 (#468): gradients of the 27B for the fast KL estimate; statistics, no KL decision read on them"}) + "\n")
        man[n] = {"docs": len(ix), "tokens": int(sum(len(T[i][0]) for i in ix)), "scored": int(sum(T[i][1][1:].sum() for i in ix)), "sources": dict(collections.Counter(rows[i]["source"] for i in ix)) if n == "T1" else {}}; print(n, man[n])
json.dump(man, open(f"{out}/manifest.json", "w"))
