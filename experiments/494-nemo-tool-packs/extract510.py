#!/usr/bin/env python3
"""extract510.py TEACH230_DIR SESSION.json NEMO_FIT.jsonl OUT.jsonl (box2, CPU; INDEX #494): candidate contexts for nemochonk-written tool turns.
A context is a w230 document (public sources only: xgap-v1 / xcorp-v1) up to its last assistant turn, tool definitions included, parsed from the Qwen render
into messages.  "ref" describes the turn that was there (no call / one call / several): it only stratifies the choice.  Candidates that are near-copies of
nemochonk's calibration documents are dropped; candidates of one session or with near-identical user text share a "group" (at most one is used)."""
import collections, json, re, sys

E, SESS, FIT, OUT = sys.argv[1:5]
SPECIAL = re.compile(r"\[/?(INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|MODEL_SETTINGS|THINK|TOOL_CALLS|TOOL_RESULTS|ARGS|IMG|CALL_ID)\]|</?s>|<unk>|<pad>")
PRE = "Reasoning effort is set to xhigh."


def call(body):
    m = re.match(r"\s*<function=([^>\n]+)>\n?(.*?)\s*</function>\s*$", body, re.S)
    if not m: return None
    args = {}
    for p in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", m[2], re.S):
        v = p[2]
        try: j = json.loads(v); v = j if not isinstance(j, str) else v
        except ValueError: pass
        args[p[1]] = v
    return {"function": {"name": m[1], "arguments": json.dumps(args, ensure_ascii=False)}}


def parse(p):
    """w465 corpus465.messages, plus tool-call ids -> (messages, tools) or None"""
    tools, out, open_ids, n = [], [], [], 0
    for m in re.finditer(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", p, re.S):
        role, c = m[1], m[2]
        if role == "system":
            t = re.search(r"<tools>\n(.*?)\n</tools>", c, re.S)
            if t:
                tools = [json.loads(x) for x in t[1].split("\n") if x.strip()]
                c = c[:c.index("# Tools")] + (c.split("</IMPORTANT>", 1)[1] if "</IMPORTANT>" in c else "")
            if c.lstrip().startswith(PRE): c = c.lstrip().split("\n", 1)[1] if "\n" in c.lstrip() else ""
            if c.strip(): out.append({"role": "system", "content": c.strip()})
        elif role == "user":
            if c.lstrip().startswith("<tool_response>"):
                for r in re.finditer(r"<tool_response>\n?(.*?)\n?</tool_response>", c, re.S):
                    if not open_ids: return None
                    i, name = open_ids.pop(0); out.append({"role": "tool", "tool_call_id": i, "name": name, "content": r[1]})
            else: out.append({"role": "user", "content": c})
        else:
            if open_ids: return None
            a = {"role": "assistant", "content": ""}
            t = re.match(r"\s*<think>\n?(.*?)\n?</think>\s*", c, re.S)
            if t:
                if t[1].strip(): a["reasoning_content"] = t[1].strip("\n")
                c = c[t.end():]
            calls = [call(x) for x in re.findall(r"<tool_call>(.*?)</tool_call>", c, re.S)]
            if any(x is None for x in calls): return None
            a["content"] = re.sub(r"<tool_call>.*?</tool_call>", "", c, flags=re.S).strip()
            if calls:
                for x in calls: n += 1; x["id"] = f"c{n:08d}"; x["type"] = "function"; open_ids.append((x["id"], x["function"]["name"]))
                a["tool_calls"] = calls
            if not a["content"] and not calls and "reasoning_content" not in a: return None
            out.append(a)
    if open_ids or not tools or not out or out[-1]["role"] not in ("user", "tool"): return None
    return out, tools


def shingles(t):
    w = re.findall(r"\w+", t.lower())
    return frozenset(" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4)))


def near(a, b): return bool(a | b) and len(a & b) >= 0.6 * len(a | b)


def main():
    sess = json.load(open(SESS))
    cand, n = [], collections.Counter()
    for s in ("tset1", "tset2"):
        meta = [json.loads(l) for l in open(f"{E}/{s}.jsonl.meta.jsonl")]
        with open(f"{E}/{s}.jsonl") as f:
            for i, (m, line) in enumerate(zip(meta, f)):
                head, turn = json.loads(line)["prompt"].rsplit("<|im_start|>assistant", 1)
                if "<tools>" not in head: n[s + " no tools"] += 1; continue
                if m["p"] > 40000: n[s + " over 40k"] += 1; continue
                assert "pisess" not in m["kind"] + str(m["src_doc"])
                q = parse(head)
                if q is None: n[s + " unparsed"] += 1; continue
                ms, tools = q
                user = " ".join(" ".join(x["content"] for x in ms if x["role"] == "user").lower().split())
                if SPECIAL.search(json.dumps([ms, tools], ensure_ascii=False)): n[s + " spells a control token"] += 1; continue
                c = turn.count("<tool_call>")
                key = sess.get(m["src_doc"]) if s == "tset1" else None
                cand.append({"id": f"{s}:{i}", "kind": m["kind"], "src_doc": m["src_doc"], "session": "|".join(map(str, key)) if key and any(key) else m["src_doc"],
                             "ref": "none" if c == 0 else "one" if c == 1 else "several", "after_tool": ms[-1]["role"] == "tool", "qwen_tokens": m["p"], "messages": ms, "tools": tools, "_s": shingles(user)})
    fit = []
    for line in open(FIT):
        p = json.loads(line)["prompt"]
        u = " ".join(re.findall(r"\[INST\](.*?)\[/INST\]", p, re.S)) or p
        fit.append(shingles(u))
    seen = collections.defaultdict(set)                                        # boilerplate (harness prompts): a shingle in > 10 sessions is no evidence
    for d in cand:
        for x in d["_s"]: seen[x].add(d["session"])
    boil = {x for x, v in seen.items() if len(v) > 10}
    for d in cand: d["_s"] = d["_s"] - boil
    index = collections.defaultdict(set)
    for k, d in enumerate(cand):
        for x in d["_s"]: index[x].add(k)
    drop = set()
    for f in fit:
        f = f - boil
        hits = collections.Counter(k for x in f if x in index for k in index[x])
        for k, c in hits.items():
            if c >= 5 and c >= 0.6 * min(len(cand[k]["_s"]), len(f)): drop.add(k)
    n["near-copy of a calibration document"] = len(drop)
    cand = [d for k, d in enumerate(cand) if k not in drop]
    parent = list(range(len(cand)))

    def root(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    first_s, first_u = {}, {}
    for k, d in enumerate(cand):
        if d["session"] in first_s: parent[root(k)] = root(first_s[d["session"]])
        else: first_s[d["session"]] = k
        for s, j in first_u.items():
            if near(d["_s"], s): parent[root(k)] = root(j); break
        else: first_u[d["_s"]] = k
    with open(OUT + ".part", "w") as f:
        for k, d in enumerate(cand):
            del d["_s"]; d["group"] = cand[root(k)]["id"]; f.write(json.dumps(d, ensure_ascii=False) + "\n")
    import os; os.replace(OUT + ".part", OUT)
    print(dict(n), "candidates", len(cand), "groups", len({d["group"] for d in cand}), dict(collections.Counter((d["id"][:5], d["ref"], d["after_tool"]) for d in cand)))


if __name__ == "__main__":
    main()
