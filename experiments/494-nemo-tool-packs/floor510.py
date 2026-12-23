#!/usr/bin/env python3
"""floor510.py W [ARM.json.rows ...] (box2, CPU; INDEX #494): the floor of the nemo-tools golden (bf16 weights against themselves at another prefill chunk size),
per document and by token class, and the floor reads against each other.  Every row is a generated (scored) position.  Needs tools/eval/typical.py beside it."""
import collections, json, sys
import numpy as np
from typical import hl, stat
from tokenizers import Tokenizer

W = sys.argv[1]
meta = [json.loads(l) for l in open(f"{W}/corpus/meta.jsonl")]
T = np.fromfile(f"{W}/golden/tokens.i32", np.int32)
THINK, ENDTHINK, CALLS, ARGS, EOS = 34, 35, 9, 32, 2
CL = ["first token", "thinking", "call-or-answer", "text", "function name", "arguments", "another call or stop", "end of a text answer"]


def classes(gen):
    """class of each generated token: what the model was deciding when it wrote it"""
    out, state, decided = [], "start", False
    for p, t in enumerate(gen):
        if state == "think": c = 1; state = "after" if t == ENDTHINK else "think"
        elif p == 0 and t == THINK: c = 0; state = "think"
        elif not decided:                                   # first token after the thought (or first of all): a call, or an answer
            c = 2; decided = True; state = "name" if t == CALLS else "text"
        elif t == CALLS: c = 6 if state == "args" else 2; state = "name"
        elif state == "name": c = 5 if t == ARGS else 4; state = "args" if t == ARGS else "name"
        elif state == "args": c = 6 if t == EOS else 5
        else: c = 7 if t == EOS else 3
        out.append(c)
    return out


C, D, o = [], [], 0
for i, m in enumerate(meta):
    gen = T[o + m["prompt_tokens"]:o + m["tokens"]]; o += m["tokens"]
    C += classes(gen); D += [i] * len(gen)
C, D = np.array(C), np.array(D); nd = len(meta); cnt = np.bincount(D, minlength=nd).astype(float)
assert o == len(T) and len(C) == sum(m["scored"] for m in meta)
files = [f"{W}/reads/floor2048.json.rows", f"{W}/reads/floor1024.json.rows"] + sys.argv[2:]
R = {f.split("/")[-1].split(".json")[0]: np.fromfile(f, np.float32).reshape(-1, 4) for f in files}
assert all(len(r) == len(C) for r in R.values())
packs = collections.defaultdict(list)
for i, m in enumerate(meta): packs[m.get("pack", "all")].append(i)
S = {a: np.bincount(D, weights=r[:, 0].astype(float), minlength=nd) for a, r in R.items()}
rng = np.random.default_rng(494)


def hlci(v):
    q = [hl(v[rng.integers(0, len(v), len(v))]) for _ in range(1000)]
    return hl(v), *np.quantile(q, (.025, .975))


print("## floor per arm (KL a token, nats)")
print("| arm | documents | typical document (HL of per-document mean KL) [95 %] | pooled mean | median token | p99 | p99.9 | max | top-1 differs |\n|---|---|---|---|---|---|---|---|---|")
for a, r in R.items():
    for name, ii in [("all", list(range(nd)))] + sorted(packs.items()) if len(packs) > 1 else [("all", list(range(nd)))]:
        ii = np.array(ii); s = np.isin(D, ii); k = r[s, 0]
        t = hlci(S[a][ii] / cnt[ii]); q = np.quantile(k, (.5, .99, .999))
        print(f"| {a} {name} | {len(ii)} | {t[0]:.5f} [{t[1]:.5f}, {t[2]:.5f}] | {k.mean():.5f} | {q[0]:.6f} | {q[1]:.4f} | {q[2]:.3f} | {k.max():.2f} | {100 * (1 - r[s, 3].mean()):.2f} % |")
names = list(R)
for a in names[1:]:
    s = stat([S[a]], [S[names[0]]])
    l = np.log(S[a][(S[a] > 0) & (S[names[0]] > 0)] / S[names[0]][(S[a] > 0) & (S[names[0]] > 0)])
    print(f"\n## {a} against {names[0]}: typical document {s['hl']:+.1f} % [{s['lo']:+.1f}, {s['hi']:+.1f}], pooled {s['pooled']:+.1f} %, {s['better']}/{s['n']} documents lower, "
          f"tail excess {s['excess']:.2f} %, sd of per-document log ratios {l.std():.2f}")
    for rho in (.05, .03):
        print(f"documents for +-{int(100 * rho)} % (95 % CI half-width) from this spread alone: {int(np.ceil((1.96 * l.std() / np.log1p(rho)) ** 2 * np.pi / 3))} (typical), pooled sd not used")
print("\n## by token class")
print("| class | tokens | documents with one | " + " | ".join(f"{a}: mean / p99 / p99.9 / top-1 differs" for a in names) + " |\n|---|---|---|" + "---|" * len(names))
for c, n in enumerate(CL + ["all"]):
    s = (C == c) if n != "all" else np.ones(len(C), bool)
    if not s.any(): continue
    cells = []
    for a in names:
        k = R[a][s, 0]; q = np.quantile(k, (.99, .999)); cells.append(f"{k.mean():.5f} / {q[0]:.3f} / {q[1]:.2f} / {int((R[a][s, 3] < .5).sum())} ({100 * (R[a][s, 3] < .5).mean():.1f} %)")
    print(f"| {n} | {int(s.sum())} | {len(set(D[s]))} | " + " | ".join(cells) + " |")
for a in names:
    share = np.bincount(C, weights=R[a][:, 0].astype(float), minlength=len(CL)); share = 100 * share / share.sum()
    print(f"share of {a}'s KL by class:", ", ".join(f"{n} {share[c]:.0f} %" for c, n in enumerate(CL)))
for key in ("called", "after_tool"):
    for v in sorted({m[key] for m in meta}, key=str):
        ii = np.array([i for i, m in enumerate(meta) if m[key] == v]); s = np.isin(D, ii)
        print(f"{key}={v}: {len(ii)} documents, " + ", ".join(f"{a} {R[a][s, 0].mean():.5f}" for a in names))
s = C == 2
print("call-or-answer positions", int(s.sum()), "| the model's own token there: a call", int((np.concatenate([T[sum(x['tokens'] for x in meta[:i]) + m['prompt_tokens']:sum(x['tokens'] for x in meta[:i + 1])] for i, m in enumerate(meta)])[s] == CALLS).sum()))
