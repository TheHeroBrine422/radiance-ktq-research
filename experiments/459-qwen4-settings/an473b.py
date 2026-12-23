#!/usr/bin/env python3
"""an473b.py W [OUT.md] -- 459's reads re-scored: the calib-style mask (an473's) against the corrected one (packs.template_written: no token the template writes),
and each arm against the single reference read or against the mean of the three reads that differ only by a one-step jitter (ref, j1, j2).  Paired bootstrap over documents."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
W = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../../corpora/packs"]   # packs.py (#491)
from packs import template_written
tk = Tokenizer.from_file("/hero/q27/w387/ckpt-q4/tokenizer-compat/tokenizer.json"); enc = lambda s: tk.encode(s, add_special_tokens=False).ids
ON, OFF = enc("<|im_start|>assistant\n<think>"), enc("<|im_start|>assistant\n<think></think>")
docs = json.load(open(W + "/kl/ref/kld.json"))["docs"]; meta = [json.loads(l) for l in open(W + "/corpus/kl.meta.jsonl")]; T = np.fromfile(W + "/kl/ref/tokens.i32", np.int32)
S0, E0, A0, NL = 248045, 248046, 74455, 198; off = []; cor = []; did = []; drop = []; o = 0
for i, (d, m) in enumerate(zip(docs, meta)):
    t = T[o:o + d["tokens"]]; o += d["tokens"]; st = np.flatnonzero(t == S0); w = np.zeros(len(t), bool)
    if not len(st): w[:] = True
    for p in st:
        if p + 1 >= len(t) or t[p + 1] != A0: continue
        q = p + 1
        while q < len(t) and t[q] != NL: q += 1
        c = q + 1
        while c < len(t) and t[c] not in (E0, S0): c += 1
        w[q + 1:c + 1 if c < len(t) and t[c] == E0 else c] = True
    tw = np.asarray(template_written(t.tolist(), ON, OFF), bool); drop += t[w & tw].tolist()
    off.append(w[1:]); cor.append((w & ~tw)[1:]); did.append(np.full(len(t) - 1, i))
did = np.concatenate(did); nd = len(docs); typ = np.array([m["type"] for m in meta]); src = np.array([m["source"] for m in meta])
MASKS = {"official": np.concatenate(off), "corrected": np.concatenate(cor)}
import collections
L = ["Template-written tokens the old mask scored: " + ", ".join(f"{tk.decode([k], skip_special_tokens=False)!r} x {v}" for k, v in collections.Counter(drop).most_common()), ""]
RAW = {os.path.basename(p)[:-len(".json.rows")]: np.fromfile(p, np.float32).reshape(-1, 4)[:, 0].astype(float) for p in sorted(glob.glob(W + "/reads/K*.json.rows"))}
G = [("all", np.ones(nd, bool))] + [(t, typ == t) for t in ("prose", "code", "chat", "tool")] + [("tool w/o when2call", (typ == "tool") & (src != "when2call"))]
rng = np.random.default_rng(473)
def ci(x, y, sel, cnt, n=4000):
    u = np.flatnonzero(sel & (cnt > 0)); b = np.random.default_rng(473).integers(0, len(u), (n, len(u))); b = u[b]
    r = 100 * (x[b].sum(1) / y[b].sum(1) - 1); return "{:+.2f} [{:+.2f}, {:+.2f}]".format(100 * (x[u].sum() / y[u].sum() - 1), *np.percentile(r, [2.5, 97.5]))
for mn, mask in MASKS.items():
    cnt = np.bincount(did[mask], minlength=nd).astype(float)
    S = {a: np.bincount(did[mask], weights=v[mask], minlength=nd) for a, v in RAW.items()}
    for K in ("2.5", "4"):
        R = {a[len(f"K{K}-"):]: x for a, x in S.items() if a.startswith(f"K{K}-") and "@" not in a}; ref = R["on-0-0_0_0"]
        mean3 = (ref + R["on-0-0_0_0-j1"] + R["on-0-0_0_0-j2"]) / 3
        for bn, base in (("the reference read", ref), ("the mean of ref, j1, j2", mean3)):
            L += [f"\n### {mn} mask, K {K}, against {bn}; {int(cnt.sum())} scored rows; base mean KL {base.sum() / cnt.sum():.5f}", "", "| arm | mean KL | " + " | ".join(n for n, _ in G) + " | chat docs' share of the change |", "|---|---|" + "---|" * (len(G) + 1)]
            for a, x in R.items():
                d = (x - base); tot = d.sum(); sh = f"{100 * d[typ == 'chat'].sum() / tot:.0f} %" if abs(tot) > .005 * base.sum() else "-"
                L.append(f"| {a} | {x.sum() / cnt.sum():.5f} | " + " | ".join(ci(x, base, s, cnt) for _, s in G) + f" | {sh} |")
    cr = {t: int(cnt[typ == t].sum()) for t in ("prose", "code", "chat", "tool")}; L.append(f"\n{mn} mask rows by type: {cr}")
    for K in ("2.5", "4"):
        x = S[f"K{K}-on-0-0_0_0"]; L.append(f"{mn} mask, K {K} reference: share of the summed KL by type " + ", ".join(f"{t} {100 * x[typ == t].sum() / x.sum():.0f} %" for t in cr) + f"; top 5 documents carry {100 * np.sort(x)[-5:].sum() / x.sum():.0f} %")
s = "\n".join(L); print(L[0])
open(sys.argv[2] if len(sys.argv) > 2 else W + "/reads/tables-b.md", "w").write(s + "\n")
