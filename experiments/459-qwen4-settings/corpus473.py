#!/usr/bin/env python3
"""corpus473.py (box2, CPU) PICKS.json CALIB.jsonl TOKENIZER_COMPAT_DIR OUTDIR -- the KL slice and the statistics corpus for Qwen4-35B-A3B from picks473.py's calib documents.
Plain documents as they are; chats are parsed out of the Qwen3.8 render and rendered with Qwen4's own template (tools, reasoning, calls, tool turns; effort high). Whole documents, no cut. A statistics document sharing >= 2 % of its 13-token windows
with the KL slice (>= 50 % for tool documents: shared schemas) is dropped; the statistics corpus stops at GOAL tokens. Writes {kl,cap}.jsonl {prompt, source} + {kl,cap}.meta.jsonl {doc, type, source, pool, tokens}."""
import json, re, sys
import jinja2, jinja2.sandbox, numpy as np
from tokenizers import Tokenizer
PK, CAL, TOKD, OUT = sys.argv[1:5]; GOAL = 1_050_000
pk = json.load(open(PK)); D = [json.loads(l) for l in open(CAL)]
tok = Tokenizer.from_file(TOKD + "/tokenizer.json"); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]); env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
def raise_exception(m): raise jinja2.TemplateError(m)
env.globals["raise_exception"] = raise_exception
TPL = env.from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", lambda m: "{#- -#}", open(TOKD + "/chat_template.jinja").read()))
PRE = "Reasoning effort is set to"


def call(body):
    m = re.match(r"\s*<function=([^>\n]+)>\n?(.*?)\s*</function>\s*$", body, re.S)
    if not m: return None
    a = {}
    for p in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", m[2], re.S):
        v = p[2]
        try: j = json.loads(v); v = j if not isinstance(j, str) else v
        except Exception: pass
        a[p[1]] = v
    return {"function": {"name": m[1], "arguments": a}}


def messages(p):
    tools, out = [], []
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
            r = re.findall(r"<tool_response>\n?(.*?)\n?</tool_response>", c, re.S) if c.lstrip().startswith("<tool_response>") else []
            out += [{"role": "tool", "content": x} for x in r] if r else [{"role": "user", "content": c}]
        else:
            a = {"role": "assistant", "content": ""}; t = re.match(r"\s*<think>\n?(.*?)\n?</think>\s*", c, re.S)
            if t: a["reasoning_content"] = t[1].strip(); c = c[t.end():]
            calls = [call(x) for x in re.findall(r"<tool_call>(.*?)</tool_call>", c, re.S)]
            if any(x is None for x in calls): return None, None
            a["content"] = re.sub(r"<tool_call>.*?</tool_call>", "", c, flags=re.S).strip()
            if calls: a["tool_calls"] = calls
            out.append(a)
    return out, tools


def render(i):
    p = D[i]["prompt"]
    if D[i]["kind"] != "chat" and "<|im_start|>" not in p: return p
    ms, tools = messages(p)
    if not ms or ms[-1]["role"] != "assistant" and not any(m["role"] == "assistant" for m in ms): return None
    try: return TPL.render(messages=ms, tools=tools or None)
    except (jinja2.TemplateError, TypeError, AttributeError) as e: print("template", i, D[i]["source"], str(e)[:100]); return None


def win(t):
    a = np.asarray(t, np.uint64)
    if len(a) < 13: return np.empty(0, np.uint64)
    h = np.zeros(len(a) - 12, np.uint64)
    for j in range(13): h = h * np.uint64(1000003) + a[j:len(a) - 12 + j]
    return h


def put(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f, open(f"{OUT}/{name}.meta.jsonl", "w") as g:
        for s, m in rows: f.write(json.dumps({"prompt": s, "source": m["source"]}) + "\n"); g.write(json.dumps(m) + "\n")
    print(name, len(rows), "docs", sum(m["tokens"] for _, m in rows), "tokens")


K = []; W = []
for x in pk["kl"]:
    s = render(x["doc"])
    if s is None: print("kl: not rendered", x["doc"], x["source"]); continue
    t = enc(s); W.append(win(t)); K.append((s, {"doc": x["doc"], "type": x["type"], "source": x["source"], "pool": x["pool"], "tokens": len(t)}))
put("kl", K); F = np.unique(np.concatenate(W)); C = []; n = 0; drop = 0
for i in pk["cap"]:
    if n >= GOAL: break
    s = render(i)
    if s is None: drop += 1; continue
    t = enc(s); w = win(t); share = float((F[np.minimum(np.searchsorted(F, w), len(F) - 1)] == w).mean()) if len(w) else 0
    if share >= (.5 if D[i]["category"] == "tools" or D[i]["source"].startswith(("swe", "nemotron-swe")) else .02): drop += 1; print("overlap", i, D[i]["source"], round(share, 3)); continue
    C.append((s, {"doc": i, "source": D[i]["source"], "pool": "qad", "tokens": len(t)})); n += len(t)
put("cap", C); print("dropped", drop)
i = next(j for j, (s, m) in enumerate(K) if m["type"] == "tool"); print(K[i][0][:1500], "\n.....\n", K[i][0][-900:])
