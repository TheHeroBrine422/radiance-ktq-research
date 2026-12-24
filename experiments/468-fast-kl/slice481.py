#!/usr/bin/env python3
"""slice481.py OUT FREE.json (box2, CPU): documents the stored gradients are taken on (2B; w481, INDEX #468).
  G   general text, category shares by scored rows = those of the judge slices K + K2 + K3 without tool calls / agentic; ~GTOK tokens
  GT  tool-call documents (category tools), ~60 documents; only 10 free ones are left, so the rest are the encoder's own statistics documents (hfit / hheld: their Hessians, no KL ever read)
cap 4096 tokens, >= 32 scored rows, seed 481.  A document that shares >= 50 % of its 8-token shingles with a document of a judge slice (K K2 K3 L AUD TL TA) is left out.
Writes OUT/{G,GT}.jsonl ({"tokens", "gen", "doc", "category", "source"}), OUT/manifest.json, OUT/ledger-lines.jsonl.  U / U2 / V1 / V2 are never opened (their documents are out through the ledger)."""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
CAP, MIN, GTOK, NGT = 4096, 32, 118000, 60


def sh(t):
    n = max(len(t) - 7, 1)
    return {hash(tuple(t[i:i + 8])) for i in range(n)}


def main():
    out, free = sys.argv[1], json.load(open(sys.argv[2])); stat = free["stat_only"]; free = free["free"]; os.makedirs(out, exist_ok=True)
    from transformers import AutoTokenizer
    from ktquant_vjp import genmask as gm
    tk = AutoTokenizer.from_pretrained("/data/w436/model"); ids = gm.special_ids(tk)
    rows = [json.loads(l) for l in open("/hero/q27/challenge/corpus/calib.jsonl")]
    judge, share = set(), collections.Counter()
    for d in ["/data/w436/data/slices/K", "/data/w436/data/slices/K2", "/data/w436/data/slices/K3"] + [f"/hero/q27/w464/data/{s}" for s in ("L", "AUD", "TL", "TA")]:
        m = json.load(open(f"{d}/kld.json")); g = np.fromfile(f"{d}/gen.u8", np.uint8); tok = np.fromfile(f"{d}/tokens.i32", np.int32); o = 0
        for x in m["docs"]:
            judge |= sh(tok[o:o + x["tokens"]].tolist()); o += x["tokens"]
            if "/w436/" in d: share[x["category"]] += int(g[x["row0"]:x["row0"] + x["tokens"] - 1 - x["score_from"]].sum())
    rng = np.random.default_rng(481); T, drop = {}, 0
    m6 = json.load(open("/data/w436/data/manifest.json")); stat = stat + m6["hheld"]["calib_docs"] + m6["hfit"]["calib_docs"]
    for i in free + [i for i in stat if rows[i]["category"] == "tools"]:
        t = np.asarray(tk.encode(rows[i]["prompt"], add_special_tokens=False), np.int32)[:CAP]
        g = np.asarray(gm.doc_gen(t, *ids), np.uint8)
        if int(g[1:].sum()) < MIN or rows[i]["source"].startswith("agent-trace"): continue
        s = sh(t.tolist())
        if len(s & judge) >= .5 * len(s): drop += 1; continue
        T[i] = (t, g)
    cat = lambda i: rows[i]["category"]
    for c in ("tools", "agentic", "long-agentic", "long"): share.pop(c, None)
    tot = sum(share.values()); G = []
    for c, w in sorted(share.items()):
        want, got = GTOK * w / tot, 0
        c_ids = [i for i in T if cat(i) == c]
        for i in [c_ids[j] for j in rng.permutation(len(c_ids))]:
            if got >= want: break
            if got + len(T[i][0]) > want * 1.5 + 600: continue
            G.append(i); got += len(T[i][0])
        print(f"{c}: want {want:.0f} got {got} of {len(c_ids)} documents")
    tl = [i for i in T if cat(i) == "tools"]; GT = [i for i in tl if i in set(free)]; tl = [i for i in tl if i not in set(free)]; GT += [tl[j] for j in rng.permutation(len(tl))[:NGT - len(GT)]]
    man = {"dropped_near_duplicates": drop}
    with open(f"{out}/ledger-lines.jsonl", "w") as fl:
        for name, ix in (("G", sorted(G)), ("GT", sorted(GT))):
            with open(f"{out}/{name}.jsonl", "w") as f:
                for i in ix:
                    f.write(json.dumps({"tokens": T[i][0].tolist(), "gen": T[i][1].tolist(), "doc": i, "category": cat(i), "source": rows[i]["source"]}) + "\n")
                    fl.write(json.dumps({"doc": i, "use": f"w481-{name}", "role": "fit-hessian", "line": "proxy-2b", "decisions": 0, "from": 0, "to": len(T[i][0]), "date": "2026-12-22",
                                         "note": "w481 (INDEX #468): stored residual stream + gradients of the 2B for the fast KL estimate; statistics, no KL decision read on them"}) + "\n")
            man[name] = {"docs": len(ix), "tokens": int(sum(len(T[i][0]) for i in ix)), "scored": int(sum(T[i][1][1:].sum() for i in ix)), "categories": dict(collections.Counter(cat(i) for i in ix)), "calib_docs": ix}
            print(name, {k: v for k, v in man[name].items() if k != "calib_docs"})
    json.dump(man, open(f"{out}/manifest.json", "w"))


main()
