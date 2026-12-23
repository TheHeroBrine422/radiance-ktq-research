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


def pack(name, text_dir=None, registry=REGISTRY, tokenizer=None):
    """-> the pack's documents; with text_dir each also carries its "prompt", checked against the stored hash.  text_dir: xcorp-v1's directory, or for the
    own-* packs w230's teach230 directory (their documents are lines of <golden>.jsonl, and documents of the bf16 golden of that name)"""
    entry = _load(registry)["packs"][name]
    docs = [dict(d) for d in entry["docs"]]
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
        if entry.get("render"):                                        # the pack's form is a re-rendering of the stored document
            assert tokenizer is not None, f"{name} is rendered with {entry['render']}: pass the model's tokenizer"
            for d in docs:
                d["prompt"] = render_thinking_off(d["prompt"], tokenizer)
                assert hashlib.sha256(d["prompt"].encode()).hexdigest()[:16] == d["sha_off"], f"{d['id']}: rendering changed"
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


# Tokens the chat template writes are never scored: the model does not produce them.
def generation_prefixes(tokenizer):
    """-> (on_ids, off_ids): what this model's template appends as the generation prompt with thinking on / off (turn header included)"""
    m = [{"role": "user", "content": "x"}]
    base = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    on, off = (tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=t) for t in (True, False))
    on_base = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False, enable_thinking=True)
    return tuple(tokenizer.encode(s, add_special_tokens=False) for s in (on[len(on_base):], off[len(base):]))


def template_written(ids, on_ids, off_ids):
    """bool per token of a rendered document: True where an assistant turn starts with text the template writes.  An empty think block (off_ids) is
    dropped whole; otherwise only the thinking-on opening (on_ids): what follows it the model wrote."""
    ids, on_ids, off_ids = list(ids), list(on_ids), list(off_ids)
    out = [False] * len(ids)
    if not on_ids: return out                                          # a template with no generation prompt (nemochonk's): the model writes all of a turn
    for k, t in enumerate(ids):
        if t != on_ids[0]: continue
        for p in (off_ids, on_ids):
            if ids[k:k + len(p)] == p: out[k:k + len(p)] = [True] * len(p); break
    return out


def render_thinking_off(prompt, tokenizer):
    """a rendered thinking-on document as the same template renders it with enable_thinking=False: the effort line of the system turn goes; history turns are
    written alike either way.  Documents already without the line are returned unchanged."""
    mark = "\u00a7SYSTEM\u00a7"
    m = [{"role": "system", "content": mark}, {"role": "user", "content": "u"}]
    on, off = (tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=t) for t in (True, False))
    head = off[:off.index(mark)]
    line = on[len(head):on.index(mark)]
    if not line: return prompt
    alone = head + line.rstrip("\n") + "<|im_end|>\n"                  # a system turn that held only the line
    if prompt.startswith(alone): return prompt[len(alone):]
    return prompt.replace(head + line, head, 1) if prompt.startswith(head + line) else prompt
