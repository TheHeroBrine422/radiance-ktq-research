#!/usr/bin/env python3
"""an473c.py W OUT.md -- 459 at K 2.5: refit split and shared_suh=sign by the lead's KL rules (typical.py): HL, pooled, excess over the bf16-at-1,024-token-steps floor,
top-1 in points, p99 / p99.9; corrected mask (packs.template_written)."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../../corpora/packs", H + "/../../tools/eval"]
from packs import template_written
from typical import stat, excess, top1, tails
W = sys.argv[1]; tk = Tokenizer.from_file("/hero/q27/w387/ckpt-q4/tokenizer-compat/tokenizer.json"); enc = lambda s: tk.encode(s, add_special_tokens=False).ids
ON, OFF = enc("<|im_start|>assistant\n<think>"), enc("<|im_start|>assistant\n<think></think>")
docs = json.load(open(W + "/kl/ref/kld.json"))["docs"]; meta = [json.loads(l) for l in open(W + "/corpus/kl.meta.jsonl")]; T = np.fromfile(W + "/kl/ref/tokens.i32", np.int32)
mask = []; did = []; o = 0
for i, d in enumerate(docs):
    t = T[o:o + d["tokens"]]; o += d["tokens"]; st = np.flatnonzero(t == 248045); w = np.zeros(len(t), bool)
    if not len(st): w[:] = True
    for p in st:
        if p + 1 >= len(t) or t[p + 1] != 74455: continue
        q = p + 1
        while q < len(t) and t[q] != 198: q += 1
        c = q + 1
        while c < len(t) and t[c] not in (248046, 248045): c += 1
        w[q + 1:c + 1 if c < len(t) and t[c] == 248046 else c] = True
    mask.append((w & ~np.asarray(template_written(t.tolist(), ON, OFF), bool))[1:]); did.append(np.full(len(t) - 1, i))
mask = np.concatenate(mask); did = np.concatenate(did)[mask]; nd = len(docs); typ = np.array([m["type"] for m in meta]); n = np.bincount(did, minlength=nd).astype(float)


def rd(p):
    r = np.fromfile(p, np.float32).reshape(-1, 4); assert len(r) == len(mask), p; r = r[mask]; return r
RAW = {os.path.basename(p)[len("K2.5-"):-len(".json.rows")]: rd(p) for p in glob.glob(W + "/reads/K2.5-*.json.rows")}
F = rd(W + "/kl/aa1024.json.rows"); AA = rd(W + "/kl/aa.json.rows")
print("columns: max over arm per column", RAW["on-0-0_0_0"].max(0), "mean", RAW["on-0-0_0_0"].mean(0), "bf16 self", AA.mean(0))
S = lambda r: np.bincount(did, weights=r[:, 0].astype(float), minlength=nd)
C = [c for c in (1, 2, 3) if set(np.unique(RAW["on-0-0_0_0"][:, c])) <= {0., 1.} and AA[:, c].mean() > .999]; assert C, "no agreement column"; C = C[-1]
T1 = lambda r: np.bincount(did, weights=r[:, C].astype(float), minlength=nd)
keep = n > 0; KS = {k: S(v)[keep] for k, v in RAW.items()}; f = S(F)[keep]; typ, nk = typ[keep], n[keep]
b0 = KS["on-0-0_0_0"]
L = [f"{keep.sum()} documents, {int(n.sum())} scored rows (corrected mask). Floor = bf16 read at 1,024-token steps: mean KL {f.sum() / nk.sum():.5f}, {100 * f.sum() / b0.sum():.1f} % of the base's {b0.sum() / nk.sum():.5f} (one floor draw). top-1 column {C}.", ""]
CMP = [("control: jitter j1 (same codes)", ["on-0-0_0_0-j1"], ["on-0-0_0_0"]), ("control: jitter j2", ["on-0-0_0_0-j2"], ["on-0-0_0_0"]),
       ("control: re-encode experts' gate_up, seed 1 vs 0", ["base-s1"], ["on-0-0_0_0"]),
       ("refit off: all", ["off-0-0_0_0"], ["on-0-0_0_0"]), ("refit off: routed experts (gate_up + down)", ["offx-0-0_0_0"], ["on-0-0_0_0"]), ("refit off: everything else", ["offr-0-0_0_0"], ["on-0-0_0_0"]),
       ("refit off: experts' gate_up, seed 0", ["offg-0-0_0_0"], ["on-0-0_0_0"]), ("refit off: experts' gate_up, seed 1", ["base-s1-offg"], ["base-s1"]),
       ("refit off: experts' gate_up, both seeds", ["offg-0-0_0_0", "base-s1-offg"], ["on-0-0_0_0", "base-s1"]),
       ("sign, seed 0", ["sign-s0"], ["on-0-0_0_0"]), ("sign, seed 1", ["sign-s1"], ["base-s1"]), ("sign, both seeds", ["sign-s0", "sign-s1"], ["on-0-0_0_0", "base-s1"])]
L += ["| comparison (new vs base) | typical doc HL % | pooled % | excess: typical % | excess: pooled % | top-1 pp | docs better |", "|---|---|---|---|---|---|---|"]
TY = ["| comparison | " + " | ".join(("prose HL", "code HL", "chat HL", "tool HL", "prose pooled", "code pooled", "chat pooled", "tool pooled")) + " |", "|---|" + "---|" * 8]
TL = ["| comparison | p99 new / base / floor | p99 change % | p99.9 new / base / floor | p99.9 change % |", "|---|---|---|---|---|"]
fq = np.quantile(F[:, 0], [.99, .999])
for name, A, B in CMP:
    a, b = [KS[x] for x in A], [KS[x] for x in B]; s = stat(a, b, boots=1000); e = excess(a, b, [f], boots=300)
    pci = np.random.default_rng(473).integers(0, len(f), (4000, len(f))); sa, sb = sum(a), sum(b); q = np.percentile(100 * (sa[pci].sum(1) / sb[pci].sum(1) - 1), [2.5, 97.5])
    ta = sum(T1(RAW[x]) for x in A)[keep] / len(A); tb = sum(T1(RAW[x]) for x in B)[keep] / len(B); t = top1(ta, tb, nk); tf = 100 * T1(F)[keep].sum() / nk.sum()
    L.append(f"| {name} | {s['hl']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] | {100 * (sa.sum() / sb.sum() - 1):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] | {e['typical']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] | {e['pooled']:+.2f} [{e['plo']:+.2f}, {e['phi']:+.2f}] | {t['pp']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] (base {t['floor']:.2f}, floor {tf:.2f}) | {s['better']}/{s['n']} |")
    h = []; p = []
    for y in ("prose", "code", "chat", "tool"):
        m = typ == y; z = stat([v[m] for v in a], [v[m] for v in b], boots=500); h.append(f"{z['hl']:+.2f} [{z['lo']:+.2f}, {z['hi']:+.2f}]"); p.append(f"{z['pooled']:+.2f}")
    TY.append(f"| {name} | " + " | ".join(h + p) + " |")
    u = tails(np.concatenate([RAW[x][:, 0] for x in A]), np.concatenate([RAW[x][:, 0] for x in B]), np.tile(did, len(A)), boots=300)
    TL.append(f"| {name} | " + " | ".join(f"{v['a']:.3f} / {v['b']:.3f} / {fq[i]:.3f} | {v['ratio']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for i, v in enumerate(u)) + " |")
s = "\n".join(L + [""] + TY + [""] + TL); print(s); open(sys.argv[2], "w").write(s + "\n")
