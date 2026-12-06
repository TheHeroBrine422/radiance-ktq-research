#!/usr/bin/env python3
"""w296 greedy.py --port P --out FILE.json [--model q] [--gen 256] -- greedy (temperature 0) completions of fixed prompts from one running
radiance server, the text and reasoning of each, for a byte comparison of two builds' decode (every generated token runs the decode band's
kernels: the byte-sum GEMV at 1 row, DFlash2's verify rows with spec on). stdlib only (python3 -I)."""
import argparse, json, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="q"); ap.add_argument("--gen", type=int, default=256)
a = ap.parse_args()
P = ["Explain in detail how a hash table handles collisions, with a short Python example.",
     "Write a story about a lighthouse keeper who finds a message in a bottle.",
     "List the steps to solve the quadratic equation 3x^2 - 7x + 2 = 0 and give both roots.",
     "Translate to French and explain the grammar: 'The children would have been playing outside if it had not rained.'"]
res = []
for p in P:
    body = {"model": a.model, "messages": [{"role": "user", "content": p}], "max_tokens": a.gen, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(req, timeout=3600).read().decode())
    m = j["choices"][0]["message"]
    res.append({"prompt": p, "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
                "usage": j.get("usage")})
json.dump(res, open(a.out, "w"), indent=1)
print("greedy", a.out, [r["usage"]["completion_tokens"] if r.get("usage") else None for r in res])
