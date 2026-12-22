#!/usr/bin/env python3 -I
"""mkcorpus463.py OUT.jsonl -- 20 documents (5 per xgap-v1 category: code / prose / chat / agentic, public text, 14,000 chars ~ 3.5-4.5k tokens each) for the build-vs-build KL smoke."""
import json, sys
CTX = "/hero/q27/w310/ctx310"
with open(sys.argv[1], "w") as f:
    for cat in ["code", "prose", "chat", "agentic"]:
        t = open(f"{CTX}/{cat}.txt").read()
        for k in range(5):
            f.write(json.dumps({"prompt": t[300000 + k * 50000: 300000 + k * 50000 + 14000], "source": cat}) + "\n")
