#!/usr/bin/env python3
"""The document-pack registry (INDEX #491).  A pack's role is fixed when registry.json is built; nothing here changes it.  Text is not in git: documents are
(id, sha256 prefix of the rendered prompt) of xcorp-v1, read from XCORP_DIR."""
import datetime, hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "registry.json")
LEDGER = os.path.join(HERE, "..", "pools", "ledger.jsonl")
LEDGER_ROLE = {"fit": "fit", "judge": "judge", "audit": "final", "reserve": "reserve", "foreign": "report-only"}


def _load(path):
    with open(path) as f: return json.load(f)


def pack(name, text_dir=None, registry=REGISTRY):
    """-> the pack's documents; with text_dir each also carries its "prompt", checked against the stored hash.  text_dir: xcorp-v1's directory, or for the
    own-* packs w230's teach230 directory (their documents are lines of <golden>.jsonl, and documents of the bf16 golden of that name)"""
    docs = [dict(d) for d in _load(registry)["packs"][name]["docs"]]
    if text_dir:
        want = {d["id"]: d for d in docs}
        for f in sorted({d.get("golden") or d["id"][len("xcorp-"):].rsplit("-", 1)[0] for d in docs}):
            with open(os.path.join(text_dir, f + ".jsonl")) as h:
                for n, line in enumerate(h):
                    r = json.loads(line); key = r.get("id") or f"{f}:{n}"
                    if key in want:
                        assert hashlib.sha256(r["prompt"].encode()).hexdigest()[:16] == want[key]["sha"], f"{key}: text changed"
                        want[key]["prompt"] = r["prompt"]
        assert all("prompt" in d for d in docs), f"{name}: documents missing under {text_dir}"
    return docs


def set(recipe, registry=REGISTRY):
    """recipe {pack name: share of the score} -> [(pack name, weight a document, documents)].  Shares are applied as weights on the per-document scores,
    not by token count: a pack's documents share its weight equally."""
    total = sum(recipe.values())
    out = []
    for name, share in recipe.items():
        docs = pack(name, registry=registry)
        out.append((name, share / total / len(docs), docs))
    return out


def note_use(name, who, purpose, date=None, registry=REGISTRY, ledger=LEDGER):
    """count one read of a pack; the first one writes its ledger lines.  -> the number of uses so far"""
    z = _load(registry); p = z["packs"][name]
    date = date or datetime.date.today().isoformat()
    if not p["uses"]:
        with open(ledger, "a") as f:
            for d in p["docs"]:
                f.write(json.dumps({"doc": d["id"], "corpus": p.get("corpus", z["corpus"]), "use": f"pack:{name}", "role": LEDGER_ROLE[p["role"]], "line": "packs", "decisions": None,
                                    "from": 0, "to": d["tokens"], "date": date, "note": f"INDEX #491 pack, first read by {who}: {purpose}"}) + "\n")
    p["uses"].append({"who": who, "purpose": purpose, "date": date})
    with open(registry + ".part", "w") as f: json.dump(z, f, indent=0)
    os.replace(registry + ".part", registry)
    return len(p["uses"])
