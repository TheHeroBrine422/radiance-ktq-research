"""an509.py KLDIR OUT.json -- (box2 or VM, numpy) KL per arm on the assistant-written positions, paired per-document bootstrap; both references
(n: w465's native bf16 trunk + MXFP4 experts; t: keptn's experts with the whole trunk in bf16). Mask as w465's: plain documents every position, chats only what
the model writes (nemochonk's template writes no think tags). Writes per-document sums to OUT.json."""
import json, os, sys
import numpy as np
K, OUT = sys.argv[1], sys.argv[2]
sp = {t["content"]: t["id"] for t in json.load(open(K + "/tokenizer.json"))["added_tokens"]}; EINST, ETR, EOS = sp["[/INST]"], sp["[/TOOL_RESULTS]"], sp["</s>"]
docs = json.load(open(K + "/ref240/kld.json"))["docs"]; meta = [json.loads(l) for l in open(K + "/kl240.meta.jsonl")]
assert len(docs) == len(meta) and all(d["source"] == m["category"] for d, m in zip(docs, meta))
T = np.fromfile(K + "/ref240/tokens.i32", np.int32); mask, doc, o = [], [], 0
for i, (d, m) in enumerate(zip(docs, meta)):
    assert d["score_from"] == 0
    t = T[o:o + d["tokens"]]; o += d["tokens"]; n = len(t) - 1; g = np.ones(n, bool)
    if m["kind"] == "chat":
        g[:] = False; on = False
        for p in range(n + 1):
            if p: g[p - 1] = on
            if t[p] in (EINST, ETR): on = True
            elif t[p] == EOS: on = False
    mask.append(g); doc.append(np.full(n, i))
mask = np.concatenate(mask); doc = np.concatenate(doc); nd = len(docs); cnt = np.bincount(doc[mask], minlength=nd).astype(float)
cat = np.array([m["category"] for m in meta]); use = np.flatnonzero(cnt > 0)
rng = np.random.default_rng(493); draws = rng.choice(use, (4000, len(use)))
arms = [a for a in ("allbf", "base", "aa", "gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent") if os.path.exists(f"{K}/{a}.done")]
arms += sorted(f[:-5] for f in os.listdir(K) if f.endswith(".done") and f[:-5] not in arms)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import typical
LBL = ("base", "allbf", "gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent")
arms = [a for a in LBL if os.path.exists(f"{K}/{a}.done")] + sorted(f[:-5] for f in os.listdir(K) if f.endswith(".done") and f[:-5] not in LBL)
dm = doc[mask]
out = {"docs": nd, "positions": int(len(doc)), "scored": int(cnt.sum()), "cnt": cnt.tolist(), "category": cat.tolist(), "arms": {}}
for ref in "nt":
    R = {}
    for a in arms:
        f = f"{K}/{a}.{ref}.json.rows"
        if not os.path.exists(f): continue
        r = np.fromfile(f, np.float32).reshape(-1, 4); assert len(r) == len(doc), (f, len(r), len(doc)); R[a] = r[mask]
    if "base" not in R: continue
    S = {a: np.bincount(dm, weights=R[a][:, 0].astype(float), minlength=nd)[use] for a in R}
    H = {a: np.bincount(dm, weights=R[a][:, 3].astype(float), minlength=nd)[use] for a in R}
    n = cnt[use]
    floors = [a for a in R if a.startswith("floor") and a.endswith("-" + ref)]
    F = [S[a] for a in floors]; fmean = float(np.mean([x.sum() for x in F]) / n.sum()) if F else 0.0
    ftop = 100 * float(np.mean([H[a].sum() for a in floors]) / n.sum()) if F else 100.0
    q = lambda a: np.quantile(R[a][:, 0], [.99, .999])
    print(f"\nreference {ref}: {len(use)} documents with scored positions, {int(n.sum())} positions; floor arms {floors or 'none yet'}: mean KL {fmean:.6f}, top-1 {ftop:.2f} %")
    if F:
        for a in floors: print(f"  {a}: mean {S[a].sum() / n.sum():.6f} p99 {q(a)[0]:.4f} p99.9 {q(a)[1]:.3f} top-1 {100 * H[a].sum() / n.sum():.2f} %")
    print("| arm | mean KL | typical vs base (HL, 95 %) | pooled vs base | excess over floor: typical (95 %) | excess pooled | top-1 minus floor, pp | p99 (vs base, 95 %) | p99.9 (vs base, 95 %) | docs better |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in R:
        if a.startswith("floor"): continue
        s = typical.stat([S[a]], [S["base"]])
        t = typical.top1(H[a], np.mean([H[x] for x in floors], 0) if F else n, n)
        tl = typical.tails(R[a][:, 0], R["base"][:, 0], dm)
        ex = typical.excess([S[a]], [S["base"]], F) if F and a != "base" else None
        out["arms"].setdefault(a, {})[ref] = {"mean": float(S[a].sum() / n.sum()), "stat": s, "excess": ex, "top1": t, "tails": tl, "docsum": S[a].tolist()}
        e1 = f"{ex['typical']:+.1f} % [{ex['lo']:+.1f}, {ex['hi']:+.1f}]" if ex else "-"
        e2 = f"{ex['pooled']:+.1f} % [{ex['plo']:+.1f}, {ex['phi']:+.1f}]" if ex else "-"
        print(f"| {a} | {S[a].sum() / n.sum():.5f} | {s['hl']:+.2f} % [{s['lo']:+.2f}, {s['hi']:+.2f}] | {s['pooled']:+.2f} % | {e1} | {e2} | {t['pp']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] | " +
              " | ".join(f"{x['a']:.4g} ({x['ratio']:+.1f} % [{x['lo']:+.1f}, {x['hi']:+.1f}])" for x in tl) + f" | {s['better']}/{s['n']} |")
    singles = [a for a in ("gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent") if a in S]
    cols = [a for a in ["allbf"] + singles if a in S]
    print("\nKL by category (pooled arm / base):\n| category | docs | share of base KL | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 3))
    cu = cat[use]
    for c in sorted(set(cu)):
        u = cu == c
        print(f"| {c} | {u.sum()} | {100 * S['base'][u].sum() / S['base'].sum():.0f} % | " + " | ".join(f"{S[a][u].sum() / S['base'][u].sum():.3f}" for a in cols) + " |")
json.dump(out, open(OUT, "w"))
