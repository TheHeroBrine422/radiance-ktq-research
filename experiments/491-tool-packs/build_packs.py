#!/usr/bin/env python3
"""build_packs.py XCORP_DIR CALIB.jsonl OWN.json OUT_REGISTRY.json USED_FILE... (colo, CPU; INDEX #491): the tool-call / agentic packs from unused xcorp-v1 documents,
plus build_own.py's model-written packs (OWN.json), which are the ones to judge on.  when2call is foreign text (its references never call, bf16 would): never in a verdict.
USED_FILE: any ledger / slice / judge list; every xcorp id in it is excluded.  Near-duplicates (same tool names and >= 60 % of the user text's word 5-shingles,
or the same user text) against calib, the used documents and earlier picks are dropped.  Only ids, hashes and labels are written, no text.  Seed 491."""
import collections, hashlib, json, random, re, sys

SOURCES = {"glaive": ("glaive-fc-v2",), "when2call": ("when2call",), "hermes": ("hermes-fc",), "agentic": ("swe-smith", "swe-rebench-openhands", "nemotron-swe")}
SIZE = {"glaive": 150, "when2call": 150, "hermes": 70, "agentic": 40}
ROLES = ("fit1", "judge1", "fit2", "judge2", "audit")
ID = re.compile(r"xcorp-(?:glaive-fc-v2|hermes-fc|when2call|swe-smith|swe-rebench-openhands|nemotron-swe)-\d+")
MSG = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)", re.S)


def parse(prompt):
    """-> (tool names, user text, labels of the reference's assistant turns)"""
    msgs = MSG.findall(prompt)
    system = msgs[0][1] if msgs and msgs[0][0] == "system" else ""
    block = system.split("<tools>")[1].split("</tools>")[0] if "<tools>" in system else ""
    tools = tuple(sorted(re.findall(r'"function": \{"name": "([^"]+)"', block)))
    user = " ".join(t for r, t in msgs if r == "user" and not t.startswith("<tool_response>"))
    turns = [t for r, t in msgs if r == "assistant"]
    calls = [t.count("<tool_call>") for t in turns]
    after = any(r == "user" and t.startswith("<tool_response>") and k + 1 < len(msgs) and msgs[k + 1][0] == "assistant" and "<tool_call>" not in msgs[k + 1][1]
                for k, (r, t) in enumerate(msgs))
    lab = {"ref": "several" if sum(calls) > 1 else "call" if sum(calls) == 1 else "decline" if tools and turns else "none",
           "answer_after_result": after, "turns": len(turns), "call_turns": sum(c > 0 for c in calls)}
    return tools, user, lab


def words(t):
    w = re.findall(r"\w+", t.lower())
    return frozenset(" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4)))


def main():
    xdir, calib, own, out, used_files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
    used = set()
    for f in used_files: used |= set(ID.findall(open(f, errors="ignore").read()))
    seen_user, by_tools = set(), collections.defaultdict(list)

    def is_dup(tools, user):
        h = hashlib.sha1(" ".join(user.lower().split()).encode()).digest()
        return h in seen_user or any(len(s & o) >= 0.6 * len(s | o) for s in [words(user)] for o in by_tools[tools])

    def remember(tools, user):
        seen_user.add(hashlib.sha1(" ".join(user.lower().split()).encode()).digest()); by_tools[tools].append(words(user))

    for line in open(calib):
        d = json.loads(line)
        if "<|im_start|>" in d["prompt"]: remember(*parse(d["prompt"])[:2])
    docs = {k: [] for k in SOURCES}
    for src, files in SOURCES.items():
        for f in files:
            for line in open(f"{xdir}/{f}.jsonl"):
                d = json.loads(line); docs[src].append(d)
    for d in (d for v in docs.values() for d in v):
        if d["id"] in used: remember(*parse(d["prompt"])[:2])
    packs, stats = {}, {}
    for src, L in docs.items():
        random.Random(f"491-{src}").shuffle(L); keep, n = [], collections.Counter(total=len(L))
        for d in L:
            if d["id"] in used: n["used"] += 1; continue
            tools, user, lab = parse(d["prompt"])
            if lab["ref"] == "none" and src != "agentic": n["no tools offered and no call"] += 1; continue
            if src != "agentic":
                if is_dup(tools, user): n["near-duplicate"] += 1; continue
                remember(tools, user)
            keep.append({"id": d["id"], "sha": hashlib.sha256(d["prompt"].encode()).hexdigest()[:16], "tokens": d["tokens"], **lab})
        n["kept"] = len(keep)
        roles = {"glaive": ROLES[:2], "hermes": ROLES[:2], "when2call": ("foreign",)}.get(src, ROLES)
        size = min(SIZE[src], len(keep) // len(roles))
        for k, role in enumerate(roles):
            packs[f"{src}-{role}"] = {"source": src, "role": role.rstrip("12"), "docs": keep[k * size:(k + 1) * size], "uses": []}
        packs[f"{src}-reserve"] = {"source": src, "role": "foreign" if src == "when2call" else "reserve", "docs": keep[len(roles) * size:], "uses": []}
        stats[src] = dict(n, pack_size=size, labels=dict(collections.Counter(d["ref"] for d in keep)), tokens={r: sum(d["tokens"] for d in packs[f"{src}-{r}"]["docs"]) for r in roles})
    o = json.load(open(own)); packs.update(o["packs"]); stats.update(o["stats"])
    json.dump({"version": 1, "corpus": "xcorp-v1", "seed": 491, "built_by": "experiments/491-tool-packs/build_packs.py", "stats": stats, "packs": packs}, open(out, "w"), indent=0)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
