#!/usr/bin/env python3 -I
"""greedy463.py PORT OUT.json -- 8 fixed greedy prompts (4 short chat questions, 4 xgap-v1 slices ~1.5k tokens), max_tokens 256, ignore_eos off.
Writes the texts + token counts; cmp463.py compares two such files (build A vs build B)."""
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
CTX = "/hero/q27/w310/ctx310"
Q = ["Explain in two paragraphs why the sky is blue.", "Write a Python function that merges two sorted lists, with a docstring and a test.",
     "What is 84 * 3 / 2? Show the steps.", "List five differences between TCP and UDP."]
P = list(Q)
for i, cat in enumerate(["code", "prose", "chat", "agentic"]):
    t = open(f"{CTX}/{cat}.txt").read()[7000 * (i + 1):7000 * (i + 1) + 5500]
    P.append(t + "\n\nContinue / respond to the text above.")
res = []
for p in P:
    body = {"model": "nemo", "messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "stream": False}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                   headers={"Content-Type": "application/json"}), timeout=600).read())
    m = r["choices"][0]["message"]
    res.append({"prompt_head": p[:60], "content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"), "usage": r.get("usage"), "finish": r["choices"][0].get("finish_reason")})
json.dump(res, open(out, "w"), indent=1)
print("greedy463: wrote", out, [x["usage"] and x["usage"].get("completion_tokens") for x in res])
