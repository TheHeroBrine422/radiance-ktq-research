#!/usr/bin/env python3
"""select507.py LEDGER.jsonl REGISTRY506.json OUT.json (box2, CPU, a few minutes) -- w507's documents: training shards, curve set, final-judge reserve.
Sources (brief): tset2 without its two tool kinds (the 27B's own answers; "chat" below) and the calib qad pool's text / code / math / multilingual / qa
documents (not chat, reasoning, tools, agentic).  Whole documents.  Excluded: w476's bad set; calib documents with a judge / check / final / audit use
dated 2026-12-15 or later; tset2 documents whose source document has such a use or is in one of w506's packs; near-copies of any excluded document
(>= 10 % of the candidate's 8-token shingles -- for tset2 of its prompt part -- shared with an excluded document's tokens: calib late documents, w480's
judge goldens dj and J; shingles in > 10 documents = templates, ignored).  Candidates that are near-copies of each other form one group, and a group
goes to one split.  Splits by group, seeded: final reserve (tset2 40 documents incl. 15 long chats, calib 100), curve (tset2 35 documents of <= 4,000
rows, calib 70), train = the rest, in a seeded order that keeps chat <= half of the rows of every prefix (shard 0 = the first ~0.3M rows)."""
import collections, json, sys
import numpy as np
LED, REG, OUT = sys.argv[1:4]; SH, BOIL, NEAR = 8, 10, 0.10
CH = "/data/q27/challenge"; CAL = f"{CH}/golden/calib"; T2 = "/hero/q27/queue/ext/gold/tset2"; J480 = ["/hero/q27/w480/gold27/dj/golden", "/hero/q27/w480/data/J"]
TEXT = {"web", "encyclopedic", "books", "legal", "science", "long", "code", "math", "multilingual", "qa"}; TOOLK = {"xg-tools-other", "xc-tools"}
L = [json.loads(l) for l in open(LED)]
late = {x["doc"] for x in L if x.get("role") in ("judge", "check", "final", "audit") and str(x.get("date")) >= "2026-12-15"}
bad = set(json.load(open("/hero/q27/w476/code/exclude476.json"))["bad"])
reg = json.load(open(REG)); p506 = {d["id"] for k, v in reg.items() if isinstance(v, dict) and "docs" in v for d in v["docs"]}
class G:
    def __init__(s, d):
        s.m = json.load(open(f"{d}/kld.json"))["docs"]; s.tok = np.memmap(f"{d}/tokens.i32", np.int32, "r"); s.off = np.concatenate([[0], np.cumsum([x["tokens"] for x in s.m])])
        import os; s.gen = np.memmap(f"{d}/gen.u8", np.uint8, "r") if os.path.exists(f"{d}/gen.u8") else None
    def toks(s, i, n=None): return np.asarray(s.tok[s.off[i]:s.off[i] + (n or s.m[i]["tokens"])])
    def rows(s, i):
        x = s.m[i]; r0, k = x["row0"], x["tokens"] - 1 - x["score_from"]
        return int(np.asarray(s.gen[r0:r0 + k]).sum()) if s.gen is not None else k
def sh(t):
    t = t.astype(np.uint64)
    if len(t) < SH: return {int(t.sum())}
    h = np.zeros(len(t) - SH + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(SH): h = h * np.uint64(1099511628211) + (t[j:len(t) - SH + 1 + j] + np.uint64(1469598103))
    return set(h.tolist())
cal = G(CAL); t2 = G(T2); R = [json.loads(l) for l in open(f"{CH}/corpus/calib.jsonl")]; pool = json.load(open("/hero/q27/w476/code/pools-v3.json"))["pool"]
M2 = [json.loads(l) for l in open(f"{T2}/corpus.meta.jsonl")]; assert len(M2) == len(t2.m)
C = []                                                                               # (key, golden, doc index, kind, rows, shingles of the comparable part)
drop = collections.Counter()
for i, m in enumerate(M2):
    if m["kind"] in TOOLK: continue
    if m["src_doc"] in late: drop["tset2: source has a late judge/check/final use"] += 1; continue
    if m["src_doc"] in p506: drop["tset2: source in a w506 pack"] += 1; continue
    C.append((f"t2:{i}", "tset2", i, m["kind"], t2.rows(i), sh(t2.toks(i, t2.m[i]["score_from"]))))
for i, r in enumerate(R):
    if pool[i] != "qad" or r["category"] not in TEXT: continue
    if i in bad: drop["calib: w476 bad"] += 1; continue
    if i in late: drop["calib: late judge/check/final use"] += 1; continue
    n = cal.rows(i)
    if n < 8: continue
    C.append((f"c:{i}", "calib", i, r["category"], n, sh(cal.toks(i))))
EX = [sh(cal.toks(i)) for i in sorted(x for x in late if isinstance(x, int))]
for d in J480: g = G(d); EX += [sh(g.toks(i)) for i in range(len(g.m))]
cnt = collections.Counter(h for s in EX + [c[5] for c in C] for h in set(s)); boil = {h for h, k in cnt.items() if k > BOIL}
exs = set().union(*EX) - boil; keep = []; near = {}
for c in C:
    s = c[5] - boil; f = len(s & exs) / max(1, len(s))
    if f >= NEAR: near[c[0]] = round(f, 3)
    else: keep.append(c)
inv = collections.defaultdict(list)
for k, c in enumerate(keep):
    for h in c[5] - boil: inv[h].append(k)
par = list(range(len(keep)))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
pr = collections.Counter()
for h, l in inv.items():
    if 1 < len(l) <= BOIL:
        for a in range(len(l)):
            for b in range(a + 1, len(l)): pr[l[a], l[b]] += 1
sz = [max(1, len(c[5] - boil)) for c in keep]
for (a, b), n in pr.items():
    if n / min(sz[a], sz[b]) >= NEAR: par[find(a)] = find(b)
grp = collections.defaultdict(list)
for k in range(len(keep)): grp[find(k)].append(k)
rng = np.random.default_rng(507); gl = list(grp.values()); gl = [gl[j] for j in rng.permutation(len(gl))]
src = lambda g: keep[g[0]][1]; rows = lambda g: sum(keep[k][4] for k in g)
split = {"final": [], "curve": [], "train": []}; need = {("tset2", "final"): 40, ("calib", "final"): 100, ("tset2", "curve"): 35, ("calib", "curve"): 70}; got = collections.Counter(); longf = 0
for g in gl:
    s = src(g); kinds = {keep[k][3] for k in g}; k = "train"
    if got[s, "final"] < need[s, "final"] and (s != "tset2" or "xg-long-chat" not in kinds or longf < 15) and (s != "tset2" or "xg-long-chat" in kinds or got[s, "final"] - longf < 25):
        k = "final"; longf += s == "tset2" and "xg-long-chat" in kinds
    elif got[s, "curve"] < need[s, "curve"] and (s != "tset2" or max(keep[j][4] for j in g) <= 4000): k = "curve"
    split[k].append(g); got[s, k] += len(g)
chat = [g for g in split["train"] if src(g) == "tset2"]; text = [g for g in split["train"] if src(g) == "calib"]; order = []; nc = nt = 0
while chat or text:                                                                 # chat <= half of every prefix (by rows), as long as text lasts
    if chat and (nc + rows(chat[0]) <= nt + 5000 or not text): g = chat.pop(0); nc += rows(g)
    else: g = text.pop(0); nt += rows(g)
    order.append(g)
ent = lambda g: [dict(key=keep[k][0], gold=keep[k][1], doc=int(keep[k][2]), kind=keep[k][3], rows=int(keep[k][4])) for k in g]
o = dict(rule=__doc__, dropped=dict(drop), near_copies_dropped=near, candidates=len(C), groups=len(gl),
         final=sum((ent(g) for g in split["final"]), []), curve=sum((ent(g) for g in split["curve"]), []), train=sum((ent(g) for g in order), []))
for k in ("final", "curve", "train"):
    e = o[k]; o[f"{k}_rows"] = {s: sum(x["rows"] for x in e if x["gold"] == s) for s in ("tset2", "calib")}; o[f"{k}_kinds"] = dict(collections.Counter(x["kind"] for x in e))
cum = np.cumsum([x["rows"] for x in o["train"]]); o["train_prefix_chat_share"] = {f"{n / 1e6:.1f}M": round(float(sum(x["rows"] for x, c in zip(o["train"], cum) if c <= n and x["gold"] == "tset2") / max(1, cum[cum <= n][-1] if (cum <= n).any() else 1)), 3) for n in (3e5, 1e6, 2e6, 3e6)}
json.dump(o, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in o.items() if k not in ("final", "curve", "train", "rule", "near_copies_dropped")}, indent=1), "near copies dropped", len(near))
