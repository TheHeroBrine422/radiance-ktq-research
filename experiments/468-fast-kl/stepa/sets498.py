#!/usr/bin/env python3
"""sets498.py JT-TEXT.jsonl REGISTRY.json (box2, CPU) -- documents of the 2B loop from D1 (n/) and of step A on the 27B (a27/); corrected mask everywhere (`gen` = tokens the model writes, #491) unless said.
  n/text       148 texts of the first loop            n/own-tools  own-tools-fit1 (50) + golden-jt2's tool turns of the first loop (49)
  n/own-agent  the 16 shortest turns of own-agent-fit1 + golden-jt1's 9 turns of the first loop
  n/JT         the judge: 400 new texts (select498.py) + own-tools-judge1 (49) + own-agent-judge2's turns of at most 8,192 tokens
  a27/DW       w480's 52 probe texts of p25b          a27/U        w480's 65 probe texts of round 1, OLD mask (their reads used it)
Leaves out fit documents that repeat a judge document (dup481.py's measure, share >= 0.3) and own-agent fit turns of a session the judge holds; writes n/sets.json and n/ledger-lines.jsonl."""
import collections, json, os, sys
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "/data/w400/vjp")
from ktquant_vjp import genmask as gm  # noqa: E402
from packs import generation_prefixes, template_written  # noqa: E402
os.chdir("/hero/q27/w481"); [os.makedirs(d, exist_ok=True) for d in ("n", "a27")]; tk = AutoTokenizer.from_pretrained("/data/w436/model"); on, off = generation_prefixes(tk); ids = gm.special_ids(tk); R = json.load(open(sys.argv[2]))["packs"]
def rec(part, doc, source, t, g, sess=None, mask=True):
    t = [int(x) for x in t]; g = np.asarray(g).astype(int); g = np.where(template_written(t, on, off), 0, g) if mask else g; return {"part": part, "doc": doc, "source": source, "tokens": t, "gen": g.tolist(), "gen2": g.tolist(), "session": sess}
class Gold:
    def __init__(s, p, mask="gen.u8.model"): s.m = json.load(open(f"{p}/kld.json"))["docs"]; s.T, s.G = np.memmap(f"{p}/tokens.i32", np.int32, "r"), np.fromfile(f"{p}/{mask}", np.uint8); s.o = np.concatenate([[0], np.cumsum([d["tokens"] for d in s.m])])
    def __call__(s, i): d = s.m[i]; t = np.asarray(s.T[s.o[i]:s.o[i + 1]]); f = d.get("score_from", 0); g = np.zeros(len(t), int); g[1 + f:] = s.G[d["row0"]:d["row0"] + len(t) - 1 - f]; return t, g
G1, G2 = (Gold(f"/hero/q27/queue/ext/gold/{x}") for x in ("tset1", "tset2")); gold = {"tset1": G1, "tset2": G2}; S = collections.defaultdict(list)
def pack(part, name, keep=lambda d: True, n=None):
    for d in sorted((d for d in R[name]["docs"] if keep(d)), key=lambda d: d["tokens"])[:n]: t, g = gold[d["golden"]](d["i"]); assert len(t) == d["tokens"]; S[part].append(rec(part.split("/")[-1], d["id"], name, t, g, d["session"]))
L = lambda p: [json.loads(l) for l in open(p)]
for d in L(sys.argv[1]): t = np.asarray(tk.encode(d["prompt"], add_special_tokens=False)); assert len(t) == d["tokens"], d["oid"]; S["JT"].append(rec("text", d["oid"], d["source"], t, gm.doc_gen(t.astype(np.int32), *ids)))
pack("JT", "own-tools-judge1"); pack("JT", "own-agent-judge2", lambda d: d["tokens"] <= 8192)
for d in S["JT"]: d["part"] = "text" if str(d["source"]).split("-")[0] != "own" else d["source"].rsplit("-", 1)[0]
for d in L("dial/text.jsonl"): S["text"].append(rec("text", d["doc"], d["source"], d["tokens"], d["gen"]))
pack("own-tools", "own-tools-fit1")
for d in L("ts/own.jsonl"): S["own-tools"].append(rec("own-tools", d["doc"], d["source"], d["tokens"], d["gen"]))
js = {d["session"] for d in S["JT"] if d["session"]}; pack("own-agent", "own-agent-fit1", lambda d: d["session"] not in js, 16)
for d in L("ts/agentic.jsonl"):
    if str(d["doc"]).startswith("jt1"): S["own-agent"].append(rec("own-agent", d["doc"], d["source"], d["tokens"], d["gen"]))
sh = lambda t: {tuple(t[i:i + 8]) for i in range(len(t) - 7)}; Q = [(k, d, sh(d["tokens"])) for k in S for d in S[k]]; df = collections.Counter(q for _, _, s in Q for q in s); Q = [(k, d, {q for q in s if df[q] <= 3}) for k, d, s in Q]; inv = collections.defaultdict(list); drop = []
for j, (k, d, s) in enumerate(Q):
    if k == "JT": [inv[q].append(j) for q in s]
for k, d, s in Q:
    if k == "JT": continue
    for j, n in collections.Counter(j for q in s for j in inv.get(q, ())).most_common(1):
        r = n / max(1, min(len(s), len(Q[j][2])))
        if r >= .3: drop.append([k, str(d["doc"]), str(Q[j][1]["doc"]), round(r, 2)])
        elif r >= .1: print("near", k, d["doc"], Q[j][1]["doc"], round(r, 2))
X = {(a, b) for a, b, _, _ in drop}; print("dropped", drop); own = collections.Counter(); seen = []
for d in list(S["own-tools"]):                                                 # jt2 turns that repeat own-tools-fit1
    s = sh(d["tokens"]); s = {q for q in s if df[q] <= 3}; r = max((len(s & o) / max(1, min(len(s), len(o))) for o in seen), default=0); seen.append(s)
    if r >= .5: X.add(("own-tools", str(d["doc"]))); own["repeats"] += 1
print(own); C = Gold("/data/q27/challenge/golden/calib"); CO = Gold("/data/q27/challenge/golden/calib", "gen.u8"); W = "/hero/q27/w480/data27"
for part, f, g in (("DW", "probelad.json", C), ("U", "probe1.json", CO)):
    for i in json.load(open(f"{W}/{f}")): t, m = g(i); S["a27/" + part].append(rec(part, i, g.m[i]["source"], t, m, mask=False))
info = {"dropped": drop}
for k, D in S.items():
    D = [d for d in D if (k, str(d["doc"])) not in X]; p = f"{k}.jsonl" if k.startswith("a27") else f"n/{k}.jsonl"; open(p, "w").writelines(json.dumps(d) + "\n" for d in D); c = collections.Counter(d["part"] for d in D); info[k] = {q: [n, sum(len(d["tokens"]) for d in D if d["part"] == q), sum(sum(d["gen"][1:]) for d in D if d["part"] == q)] for q, n in c.items()}; print(k, info[k], "longest", max(len(d["tokens"]) for d in D))
json.dump(info, open("n/sets.json", "w"), indent=0)
say = lambda doc, use, role, line, dec, note: json.dumps({"doc": doc, "use": use, "role": role, "line": line, "decisions": dec, "date": "2026-12-23", "note": note}) + "\n"
with open("n/ledger-lines.jsonl", "w") as f:
    for d in S["JT"]: f.write(say(d["doc"], "w498-JT", "judge", "proxy-2b", 1, "w498 (INDEX #468): judge slice of the 2B equalizing loop started from D1 (text decides); own-* = the packs own-tools-judge1 / own-agent-judge2, read with the 2B"))
    for k in ("text", "own-tools", "own-agent"):
        for d in S[k]:
            if (k, str(d["doc"])) not in X: f.write(say(d["doc"], "w498-nloop", "fit", "proxy-2b", 3, "w498 (INDEX #468): pricing documents of the 2B equalizing loop started from D1"))
    for k, u in (("a27/DW", "w498-a27dw"), ("a27/U", "w498-a27u")):
        for d in S[k]: f.write(say(d["doc"], u, "fit", "v4", 1, "w498 (INDEX #468), step A on the 27B: one pricing pass on w480's probe texts, go / no-go only"))
print(sum(1 for _ in open("n/ledger-lines.jsonl")), "ledger lines")
