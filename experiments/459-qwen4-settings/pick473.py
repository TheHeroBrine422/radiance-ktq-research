#!/usr/bin/env python3
"""pick473.py (VM, no text read) -- choose calib documents for the Qwen4 slices from the pool file, the ledger and the per-document sources:
kl = 150 fit-pool documents, stratified by text type in the pool's own mix (tools excluded there), + 80 tool / agent documents (search pool first, then fit), least used first, whole, <= 16,384 tokens.
cap = the statistics corpus: qad-pool documents (whole, <= 16,384 tokens) in random order; corpus473.py cuts the list at its token goal. Documents a ledger line marks final / judge, or in exclude-branches.json (w436-U, kl438H, w437-held, U2, kl464B) are left out of both.
usage: pick473.py CALIB_SOURCES.json CALIB_TOKENS.json OUT.json"""
import collections, json, os, random, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
src = json.load(open(sys.argv[1])); tok = json.load(open(sys.argv[2])); pool = json.load(open(f"{R}/corpora/pools/pools-v3.json"))["pool"]
L = [json.loads(l) for l in open(f"{R}/corpora/pools/ledger.jsonl")]
dec = collections.Counter(); bad = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exclude-branches.json"))))   # held-out / one-time slices recorded only on other workers' branches
for x in L:
    if not isinstance(x["doc"], int): continue
    if x["role"] in ("select", "check", "monitor"): dec[x["doc"]] += x.get("decisions") or 1
    if x["role"] in ("final", "judge") or "held" in x["use"] or x["use"] in ("w446-U2",): bad.add(x["doc"])


def typ(i):
    s = src[i]
    if s in ("glaive-fc-v2", "when2call", "hermes-fc") or s.startswith(("swe-", "nemotron-swe", "agent-trace")): return "tool"
    if s == "wildchat" or s.startswith("smoltalk2") or s == "openthoughts3": return "chat"
    return "code" if s in ("stackv2-edu", "the-stack-smol-xl") else "prose"


rng = random.Random(473); CAP = 16384
key = {i: (dec[i], rng.random()) for i in range(len(pool))}
fit = [i for i in range(len(pool)) if pool[i] == "fit" and 64 <= tok[i] <= CAP and i not in bad]
cnt = collections.Counter(typ(i) for i in fit if typ(i) != "tool"); n = sum(cnt.values()); want = {"code": round(150 * cnt["code"] / n), "chat": max(24, round(150 * cnt["chat"] / n))}; want["prose"] = 150 - sum(want.values())
kl = []
for t, m in want.items(): kl += sorted((i for i in fit if typ(i) == t), key=key.get)[:m]
tools = sorted((i for i in range(len(pool)) if pool[i] in ("fit", "search") and typ(i) == "tool" and 64 <= tok[i] <= CAP and i not in bad), key=lambda i: (pool[i] != "search",) + key[i])
ag = [i for i in tools if src[i].startswith(("swe-", "nemotron-swe", "agent-trace"))]; fc = [i for i in tools if i not in set(ag)]
kl += ag + fc[:80 - len(ag)]
cap = [i for i in range(len(pool)) if pool[i] == "qad" and 64 <= tok[i] <= CAP and i not in bad]; rng.shuffle(cap)
json.dump({"kl": [{"doc": i, "type": typ(i), "source": src[i], "pool": pool[i], "decisions": dec[i], "tok38": tok[i]} for i in sorted(kl)], "cap": cap}, open(sys.argv[3], "w"))
print("kl", len(kl), collections.Counter((typ(i), pool[i]) for i in kl), "tokens", sum(tok[i] for i in kl), "decisions max", max(dec[i] for i in kl), "| cap", len(cap), sum(tok[i] for i in cap), "| left out", len(bad))
print(collections.Counter(typ(i) for i in cap[:600]))
