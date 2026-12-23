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
out = {"docs": nd, "positions": int(len(doc)), "scored": int(cnt.sum()), "cnt": cnt.tolist(), "category": cat.tolist(), "arms": {}}
for ref in "nt":
    S, top1 = {}, {}
    for a in arms:
        f = f"{K}/{a}.{ref}.json.rows"
        if not os.path.exists(f): continue
        r = np.fromfile(f, np.float32).reshape(-1, 4); assert len(r) == len(doc), (f, len(r), len(doc))
        S[a] = np.bincount(doc[mask], weights=r[mask, 0].astype(float), minlength=nd); top1[a] = float(r[mask, 3].mean())
    if "base" not in S: continue
    def boot(f): p = f(use); b = np.array([f(x) for x in draws]); return float(p), float(np.quantile(b, .05)), float(np.quantile(b, .95))
    kl = lambda a: (lambda x: S[a][x].sum() / cnt[x].sum())
    print(f"\nreference {ref}: {nd} docs, {int(cnt.sum())} scored positions\n| arm | KL [90 % CI] | arm / base | base - arm (gain) | share of all-bf16 gain | top-1 % |\n|---|---|---|---|---|---|")
    for a in S:
        k = boot(kl(a)); r = boot(lambda x: S[a][x].sum() / S["base"][x].sum()); g = boot(lambda x: (S["base"][x].sum() - S[a][x].sum()) / cnt[x].sum())
        sh = boot(lambda x: (S["base"][x].sum() - S[a][x].sum()) / (S["base"][x].sum() - S["allbf"][x].sum())) if "allbf" in S else (np.nan,) * 3
        out["arms"].setdefault(a, {})[ref] = {"kl": k, "ratio": r, "gain": g, "share": sh, "top1": top1[a], "docsum": S[a].tolist()}
        print(f"| {a} | {k[0]:.5f} [{k[1]:.5f}, {k[2]:.5f}] | {r[0]:.4f} [{r[1]:.4f}, {r[2]:.4f}] | {g[0]:+.5f} [{g[1]:+.5f}, {g[2]:+.5f}] | {sh[0]:.2f} [{sh[1]:.2f}, {sh[2]:.2f}] | {100 * top1[a]:.2f} |")
    singles = [a for a in ("gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent") if a in S]
    print("\nKL by category (arm / base):\n| category | docs | " + " | ".join(["allbf"] + singles) + " |\n|" + "---|" * (len(singles) + 3))
    for c in sorted(set(cat)):
        u = use[cat[use] == c]
        print(f"| {c} | {len(u)} | " + " | ".join(f"{S[a][u].sum() / S['base'][u].sum():.3f}" for a in ["allbf"] + singles if a in S) + " |")
json.dump(out, open(OUT, "w"))
