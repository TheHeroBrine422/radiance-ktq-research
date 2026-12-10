#!/usr/bin/env python3
"""w328 client328.py PORT PHASE OUTDIR CORPUS -- greedy requests with logprobs (saved verbatim) and, in phase kld, the corpus documents as `record` requests (max_tokens 0)."""
import json, sys, urllib.request
port, phase, out, corpus = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
docs = [json.loads(l) for l in open(corpus)]
def post(body):
    r = urllib.request.Request(f"http://localhost:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
model = json.load(open(out + "/models.json"))["data"][0]["id"]
res = []
for d in docs[:3]:
    r = post({"model": model, "prompt": d["prompt"][:600], "max_tokens": 24, "temperature": 0, "logprobs": 5})
    r.pop("id", None); r.pop("created", None)
    res.append(r)
json.dump(res, open(out + "/greedy.json", "w"), sort_keys=True, indent=1)
print("greedy:", [r["choices"][0]["text"][:40] for r in res])
if phase == "kld":
    rec = []
    for i, d in enumerate(docs):
        r = post({"model": model, "prompt": d["prompt"], "max_tokens": 0, "record": {"top": 512, "tag": "w328", "source": d["source"]}})
        rec.append(r.get("record"))
    json.dump(rec, open(out + "/record-replies.json", "w"), indent=1)
    print("recorded", len(rec))
