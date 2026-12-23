#!/usr/bin/env python3
"""select510.py CAND.jsonl OUT.jsonl (VM, CPU, mistral-common venv; INDEX #494): the contexts to generate on.  One a group (session / near-identical request),
at most 30,000 nemochonk tokens, a third where the turn that was there called nothing, a third of the list at reasoning_effort low.  Seed 494."""
import collections, json, random, sys
import nemo

CAND, OUT = sys.argv[1:3]
CAP, WANT = 30000, {"none": 45, "several": 30, "one": 60}
cand = [json.loads(l) for l in open(CAND)]
rng = random.Random(494); rng.shuffle(cand)
used, picked, bad, size = set(), [], collections.Counter(), {}


def take(d):
    if d["group"] in used: return False
    try: n = len(nemo.encode(d["messages"], d["tools"], "high"))
    except Exception as e: bad[type(e).__name__ + ": " + str(e)[:80]] += 1; return False
    if n > CAP: bad["over 30k"] += 1; return False
    used.add(d["group"]); d["tokens_high"] = n; picked.append(d); return True


def fill(pool, k):
    for d in pool:
        if k <= 0: break
        k -= take(d)
    return k


fill([d for d in cand if d["id"].startswith("tset1") and 26000 <= d["qwen_tokens"] <= 33000], 7)       # a few near 30k
for ref, want in WANT.items():
    have = sum(d["ref"] == ref for d in picked)
    a = [d for d in cand if d["ref"] == ref and d["id"].startswith("tset1")]
    b = [d for d in cand if d["ref"] == ref and d["id"].startswith("tset2")]
    if ref == "none": left = fill(a, 16); fill([d for d in b if d["after_tool"]], 12); fill(b, want - sum(d["ref"] == ref for d in picked))
    else:
        left = fill(a, round(.68 * want) - have); fill(b, want - sum(d["ref"] == ref for d in picked)); fill(a, want - sum(d["ref"] == ref for d in picked))
rng.shuffle(picked)
effort = ["low" if i % 3 == 0 else "high" for i in range(len(picked))]; rng.shuffle(effort)
with open(OUT, "w") as f:
    for k, (d, e) in enumerate(zip(picked, effort)):
        d.update(k=k, effort=e, seed=494000 + k); d["prompt_tokens"] = len(nemo.encode(d["messages"], d["tools"], e)); f.write(json.dumps(d, ensure_ascii=False) + "\n")
T = sorted(d["prompt_tokens"] for d in picked)
print(len(picked), "picked; refused", dict(bad))
print("ref", dict(collections.Counter(d["ref"] for d in picked)), "source", dict(collections.Counter(d["id"][:5] for d in picked)), "after a tool result", sum(d["after_tool"] for d in picked), "effort", dict(collections.Counter(effort)))
print("prompt tokens: median", T[len(T) // 2], "sum", sum(T), "bands", {b: sum(lo <= t < hi for t in T) for b, lo, hi in (("<2k", 0, 2000), ("2-8k", 2000, 8000), ("8-16k", 8000, 16000), ("16-24k", 16000, 24000), ("24-30k", 24000, 30001))})
print("kinds", dict(collections.Counter(d["kind"] for d in picked)))
