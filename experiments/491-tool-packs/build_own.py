#!/usr/bin/env python3
"""build_own.py SESSION.json OUT.json (box2, CPU; INDEX #491): own-agent / own-tools packs from w230's model-written turns (tset1 / tset2, bf16 goldens exist).
own-agent: tset1 cuts with a 4-16k prefix, whole sessions, >= 100 turns a pack.  own-tools: the tset2 documents with tools offered, calls and declines balanced.
Near-copies by user text (equal, or >= 60 % Jaccard / containment of word 5-shingles, boilerplate shingles aside) against the comparison pools are dropped;
inside a set they are kept together (own-agent) or dropped (own-tools).  Seed 491."""
import collections, glob, hashlib, json, random, re, sys
import numpy as np
from tokenizers import Tokenizer

Q, H = "/data/q27", "/hero/q27"
E = f"{H}/queue/ext"
USER = re.compile(r"<\|im_start\|>user\n(.*?)(?:<\|im_end\|>|$)", re.S)
REFS = [f"{H}/w464/data/*", f"{H}/w464/V/V*", f"{H}/w464/gold27/*/golden", f"{H}/w480/data/J", f"{H}/w480/gold27/*/golden", f"{H}/w500/slices/*", f"{H}/w500/gold/*/golden",
        f"{Q}/pools338/*/golden", f"{H}/queue/slices/golden-jt[12]"]
tk = Tokenizer.from_file(f"{Q}/models/qwen38-27b-bf16/tokenizer.json")


def user_text(prompt):
    u = [t for t in USER.findall(prompt) if not t.lstrip().startswith("<tool_response>")]
    return " ".join(" ".join(u or [prompt]).lower().split())


def shingles(t):
    w = re.findall(r"\w+", t)
    return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


def ref_texts():
    n = collections.Counter()
    for pat in REFS:
        for d in sorted(glob.glob(pat)):
            try: docs = json.load(open(f"{d}/kld.json"))["docs"]; tok = np.memmap(f"{d}/tokens.i32", np.int32, "r")
            except (FileNotFoundError, NotADirectoryError, KeyError): continue
            at = 0
            for x in docs:
                n[pat] += 1
                yield user_text(tk.decode(tok[at:at + x["tokens"]].tolist(), skip_special_tokens=False)); at += x["tokens"]
    for line in open(f"{Q}/challenge/corpus/calib.jsonl"):
        n["calib"] += 1; yield user_text(json.loads(line)["prompt"])
    print("reference documents", dict(n), file=sys.stderr)


def main():
    sess, out = json.load(open(sys.argv[1])), sys.argv[2]
    sets = {}
    for s in ("tset1", "tset2"):
        meta = [json.loads(l) for l in open(f"{E}/gold/{s}/corpus.meta.jsonl")]; prompts = [json.loads(l)["prompt"] for l in open(f"{E}/teach230/{s}.jsonl")]
        docs = json.load(open(f"{E}/gold/{s}/kld.json"))["docs"]
        assert len(meta) == len(prompts) == len(docs) and all(m["tokens"] == d["tokens"] for m, d in zip(meta, docs))
        sets[s] = []
        for i, (m, p) in enumerate(zip(meta, prompts)):
            head, turn = p.rsplit("<|im_start|>assistant", 1)
            take = m["band"] == 0 if s == "tset1" else "<tools>" in p
            if not take: continue
            u = user_text(head)
            sets[s].append({"id": f"{s}:{i}", "golden": s, "i": i, "sha": hashlib.sha256(p.encode()).hexdigest()[:16], "tokens": m["tokens"], "rows": m["gen_rows"], "ref": "call" if "<tool_call>" in turn else "decline" if s == "tset2" else "no call",
                            "setting": m["setting"], "session": "|".join(map(str, sess[m["src_doc"]])) if s == "tset1" and any(sess.get(m["src_doc"], [])) else m["src_doc"], "_u": u, "_s": shingles(u)})
    cand = [d for v in sets.values() for d in v]
    index = collections.defaultdict(set)
    for k, d in enumerate(cand):
        for x in d["_s"]: index[x].add(k)
    exact = collections.defaultdict(list)
    for k, d in enumerate(cand): exact[d["_u"]].append(k)
    seen = collections.Counter(); refs = []
    for u in ref_texts():                                             # boilerplate: a shingle in > 10 reference documents is no evidence
        s = shingles(u) & index.keys(); seen.update(s); refs.append((u, s))
    near = set()
    for u, s in refs:
        near.update(exact.get(u, []))
        s = {x for x in s if seen[x] <= 10}
        hits = collections.Counter(k for x in s for k in index[x])
        for k, c in hits.items():
            own = sum(seen[x] <= 10 for x in cand[k]["_s"])
            if c >= 5 and c >= 0.6 * min(own, len(s)): near.add(k)
    drop = {cand[k]["id"] for k in near}
    packs, stats = {}, {}
    # own-agent: sessions, joined when two share a near-identical first request
    L = [d for d in sets["tset1"] if d["id"] not in drop]
    parent = {d["session"]: d["session"] for d in L}

    def root(x):
        while parent[x] != x: x = parent[x]
        return x
    first = {}                                                        # user text -> (shingles, session) of the first document with it
    for d in L:
        for u, (s, g) in first.items():
            if d["_u"] == u or len(d["_s"] & s) >= 0.6 * len(d["_s"] | s): parent[root(d["session"])] = root(g); break
        else: first[d["_u"]] = (d["_s"], d["session"])
    groups = collections.defaultdict(list)
    for d in L: groups[root(d["session"])].append(d)
    keys = sorted(groups); random.Random("491-own-agent").shuffle(keys)
    names = ["fit1", "judge1", "judge2"]
    for name in names: packs[f"own-agent-{name}"] = []
    packs["own-agent-reserve"] = []
    k = 0
    for g in keys:
        while k < len(names) and len(packs[f"own-agent-{names[k]}"]) >= 100: k += 1
        packs[f"own-agent-{names[k] if k < len(names) else 'reserve'}"] += groups[g]
    for name in names:                                                # a pack under 100 turns is not one
        if len(packs[f"own-agent-{name}"]) < 100: packs["own-agent-reserve"] += packs.pop(f"own-agent-{name}")
    stats["own-agent"] = {"candidates": len(sets["tset1"]), "near-copies": len(sets["tset1"]) - len(L), "session groups": len(groups)}
    # own-tools: one document each
    used, L = set(), []
    for d in sets["tset2"]:
        if d["id"] in drop or d["_u"] in used: continue
        used.add(d["_u"]); L.append(d)
    packs["own-tools-fit1"], packs["own-tools-judge1"] = [], []
    for lab in ("call", "decline"):
        v = [d for d in L if d["ref"] == lab]; random.Random(f"491-own-tools-{lab}").shuffle(v)
        packs["own-tools-fit1"] += v[0::2]; packs["own-tools-judge1"] += v[1::2]
    stats["own-tools"] = {"candidates": len(sets["tset2"]), "near-copies or repeats": len(sets["tset2"]) - len(L), "labels": dict(collections.Counter(d["ref"] for d in L))}
    res = {}
    for name, v in packs.items():
        src, role = name.rsplit("-", 1)
        random.Random(f"491-{name}").shuffle(v)
        res[name] = {"note": "model-written turns (IQ6R-V4), w230 teacher data: trained V1.1 and FTR runs, so invalid for levels trained on it; fine for V1 / encoder tests", "source": src, "role": role.rstrip("12"), "corpus": "w230-tset1" if src == "own-agent" else "w230-tset2", "docs": [{k: x for k, x in d.items() if not k.startswith("_")} for d in v], "uses": []}
        stats.setdefault(name, {"turns": len(v), "sessions": len({d["session"] for d in v}), "tokens": sum(d["tokens"] for d in v), "scored": sum(d["rows"] for d in v), "calls": sum(d["ref"] == "call" for d in v)})
    json.dump({"stats": stats, "packs": res}, open(out, "w"), indent=0)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
