#!/usr/bin/env python3
"""dslice481.py OUT USES.json POOLS.json (box2, CPU): documents of the 2B per-tensor error dial.
Calib fit / search / qad documents whose ledger lines are only statistics, encoder fits or 2B-loop slices (OK; `agentic` also documents without a line), NOT in kl464B, NOT in w480's judge slice J, and not among `price`'s own probe / confirm documents (so that agreement with `price` is between
different documents).  Near-copies (>= 50 % of 8-token shingles that fewer than 3 judge documents share) of a J document are left out.  Cap 4,096 tokens as in J, agentic 8,192.
text: category shares = scored rows of J's predecessor slices K + K2 + K3 (as store481's G), ~150k tokens; tools: every document left; agentic: every document left except the user's own traces."""
import collections, json, os, sys
import numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True); U = json.load(open(sys.argv[2])); pool = json.load(open(sys.argv[3]))["pool"]; TOK = 150000
OK = {"w473-cap", "w409-swj-rows", "w436-hfit", "w436-hheld", "w437-fit", "w476-head-fit", "w479-fisher", "w464-AUD", "w464-TA", "w475-FIT", "w475-swj", "w400-wsp-A", "w400-wsp-F", "w400-wsp-R", "w436-K", "w436-K3"}
rows = [json.loads(l) for l in open("/hero/q27/challenge/corpus/calib.jsonl")]; C = "/data/q27/challenge/golden/calib"; m = json.load(open(f"{C}/kld.json"))["docs"]; off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])]); tok = np.memmap(f"{C}/tokens.i32", np.int32, "r"); gen = np.memmap(f"{C}/gen.u8", np.uint8, "r")
def mask(i): d = m[i]; g = np.zeros(d["tokens"], np.uint8); g[1 + d["score_from"]:] = gen[d["row0"]:d["row0"] + d["tokens"] - 1 - d["score_from"]]; return g
sh = lambda t: {hash(tuple(t[i:i + 8])) for i in range(max(len(t) - 7, 1))}
J = "/hero/q27/w480/data/J"; jd = json.load(open(f"{J}/kld.json"))["docs"]; jt = np.fromfile(f"{J}/tokens.i32", np.int32); DF = collections.Counter(); o = 0
for d in jd: DF.update(sh(jt[o:o + d["tokens"]].tolist())); o += d["tokens"]
jids = {d["id"] for d in jd}; big = set(json.load(open("/hero/q27/w464/data/kl464B.json"))); drop = collections.Counter(); T = {}
for i, r in enumerate(rows):
    c = r["category"]; u = set(U.get(str(i), {}))
    if pool[i] not in ("fit", "search", "qad") or i in big or i in jids or not u <= OK or not (u or c == "agentic"): continue
    if r["source"].startswith("agent-trace") or c in ("long", "long-agentic"): drop["trace / long"] += 1; continue
    n = 8192 if c == "agentic" else 4096; t, g = np.asarray(tok[off[i]:off[i + 1]][:n]), mask(i)[:n]
    if int(g[1:].sum()) < (8 if c in ("tools", "agentic") else 32): drop[f"few scored rows, {c}"] += 1; continue
    s = {x for x in sh(t.tolist()) if DF[x] < 3}
    if sum(x in DF for x in s) >= .5 * max(len(s), 1): drop[f"near-copy of J, {c}"] += 1; continue
    T[i] = (t, g)
print("left out", dict(drop)); share = collections.Counter()
for s in ("K", "K2", "K3"):
    k = json.load(open(f"/data/w436/data/slices/{s}/kld.json"))["docs"]; g = np.fromfile(f"/data/w436/data/slices/{s}/gen.u8", np.uint8)
    for x in k:
        if x["category"] not in ("tools", "agentic", "long", "long-agentic"): share[x["category"]] += int(g[x["row0"]:x["row0"] + x["tokens"] - 1 - x["score_from"]].sum())
rng = np.random.default_rng(48123); tot = sum(share.values()); P = {"text": [], "tools": [i for i in T if rows[i]["category"] == "tools"], "agentic": [i for i in T if rows[i]["category"] == "agentic"]}
for c, w in sorted(share.items()):
    ids = [i for i in T if rows[i]["category"] == c]; got, want, n = 0, TOK * w / tot, 0
    for i in [ids[j] for j in rng.permutation(len(ids))]:
        if got >= want: break
        if got + len(T[i][0]) > want * 1.3 + 600: continue
        P["text"].append(i); got += len(T[i][0]); n += 1
    print(f"{c}: want {want:.0f} tokens, got {got} in {n} documents")
with open(f"{out}/ledger-lines.jsonl", "w") as fl:
    for p, ix in P.items():
        rng.shuffle(ix)
        with open(f"{out}/{p}.jsonl", "w") as f:
            for i in ix:
                f.write(json.dumps({"tokens": T[i][0].tolist(), "gen": T[i][1].tolist(), "doc": i, "category": rows[i]["category"], "source": rows[i]["source"], "part": p}) + "\n")
                fl.write(json.dumps({"doc": i, "use": f"w481-dial-{p}", "role": "fit", "line": "proxy-2b", "decisions": 1, "from": 0, "to": len(T[i][0]), "date": "2026-12-23", "note": "w481 (#468): per-tensor error dial of the 2B; an allocation is fitted on it"}) + "\n")
        print(p, len(ix), "documents", sum(len(T[i][0]) for i in ix), "tokens", int(sum(T[i][1][1:].sum() for i in ix)), "scored rows", dict(collections.Counter(rows[i]["source"] for i in ix)) if p != "text" else "")
