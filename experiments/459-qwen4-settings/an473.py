#!/usr/bin/env python3
"""an473.py REFDIR READSDIR META [OUT.md] -- tables of the Qwen4 arms on scored positions (what the model writes itself: every row of a plain document, assistant turns up to and including <|im_end|> of a chat; the genmask181 rule).
Per arm: pooled KL and its change against the reference arm on-0-0_0_0 of the same K, paired bootstrap over documents (95 %), all documents and per text type, halves of the documents, and with the bf16 floor subtracted. REP reads (@2) are listed as arms."""
import glob, json, os, sys
import numpy as np
RD, DD, META = sys.argv[1:4]; docs = json.load(open(RD + "/kld.json"))["docs"]; meta = [json.loads(l) for l in open(META)]; T = np.fromfile(RD + "/tokens.i32", np.int32); assert len(docs) == len(meta)
S0, E0, A0, NL = 248045, 248046, 74455, 198; mask = []; did = []; o = 0
for i, (d, m) in enumerate(zip(docs, meta)):
    t = T[o:o + d["tokens"]]; o += d["tokens"]; assert d["tokens"] == m["tokens"] and d["score_from"] == 0, (i, d, m); st = np.flatnonzero(t == S0); w = np.zeros(len(t), bool)
    if not len(st): w[:] = True
    for p in st:
        if p + 1 >= len(t) or t[p + 1] != A0: continue
        q = p + 1
        while q < len(t) and t[q] != NL: q += 1
        c = q + 1
        while c < len(t) and t[c] not in (E0, S0): c += 1
        w[q + 1:c + 1 if c < len(t) and t[c] == E0 else c] = True
    mask.append(w[1:]); did.append(np.full(len(t) - 1, i))
mask = np.concatenate(mask); did = np.concatenate(did); nd = len(docs); cnt = np.bincount(did[mask], minlength=nd).astype(float); typ = np.array([m["type"] for m in meta]); half = np.arange(nd) % 2


def rd(p):
    r = np.fromfile(p, np.float32).reshape(-1, 4); assert len(r) == len(did), p; return np.bincount(did[mask], weights=r[mask, 0].astype(float), minlength=nd)


L = [f"{nd} documents, {len(did)} positions, {int(cnt.sum())} scored: " + ", ".join(f"{t} {(typ == t).sum()} docs / {int(cnt[typ == t].sum())}" for t in sorted(set(typ))) + "\n"]; TY = ["prose", "code", "chat", "tool"]
def ci(f, sel, n=4000): u = np.flatnonzero(sel & (cnt > 0)); b = np.random.default_rng(473).integers(0, len(u), (n, len(u))); return f(u), *np.percentile([f(u[x]) for x in b], [2.5, 97.5])
ev = np.ones(nd, bool); F = {}
L += ["| bf16 against itself | mean KL, scored | " + " | ".join(TY) + " |", "|---|---|" + "---|" * len(TY)]
for a in ("aa", "aa1024"):
    p = f"{RD}/../{a}.json.rows"
    if os.path.exists(p): x = F[a] = rd(p); L.append(f"| {a} | " + " | ".join("{:.5f} [{:.5f}, {:.5f}]".format(*ci(lambda u: x[u].sum() / cnt[u].sum(), s)) for s in [ev] + [typ == t for t in TY]) + " |")
fl = F.get("aa1024", np.zeros(nd)); KL = {}
for K in ("2.5", "4"):
    R = {os.path.basename(p)[len(f"K{K}-"):-len(".json.rows")]: rd(p) for p in sorted(glob.glob(f"{DD}/K{K}-*.json.rows"))}; ref = R.get("on-0-0_0_0")
    KL[K] = {a: float(x.sum() / cnt.sum()) for a, x in R.items()}
    if ref is None: continue
    L += [f"\n### K {K}: change of KL vs `on-0-0_0_0` (refit on, today's swj, no C9), %", "", "| arm | mean KL | all | even docs | odd docs | " + " | ".join(TY) + " | above the floor |", "|---|---|---|---|---|" + "---|" * (len(TY) + 1)]
    for a, x in R.items():
        c = lambda s, y=ref: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*ci(lambda u: 100 * (x[u].sum() / y[u].sum() - 1), s)); pt = lambda s: f"{100 * (x[s].sum() / ref[s].sum() - 1):+.2f}"
        L.append(f"| {a} | {x.sum() / cnt.sum():.5f} | " + (" | ".join(["ref"] * 8) + " |" if a == "on-0-0_0_0" else f"{c(ev)} | {pt(half == 0)} | {pt(half == 1)} | " + " | ".join(c(typ == t) for t in TY) + f" | {100 * ((x - fl).sum() / (ref - fl).sum() - 1):+.2f} |"))
s = "\n".join(L); print(s)
if len(sys.argv) > 4: open(sys.argv[4], "w").write("# 459: Qwen4-35B-A3B, post-encode settings\n\n" + s + "\n")
json.dump(KL, open(f"{DD}/pooled.json", "w"), indent=1)
