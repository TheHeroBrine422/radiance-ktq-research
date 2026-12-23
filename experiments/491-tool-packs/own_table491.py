#!/usr/bin/env python3
"""own_table491.py (box2, CPU): KL by token class on the model-written turns (own-tools, 40 turns of own-agent-fit1; reads-own/) beside the foreign tool documents of
klF + kl460T (reads/), all under the corrected mask; 90 % bootstrap over documents (own-agent: sessions)."""
import json, os
import numpy as np
from transformers import AutoTokenizer
from classify491 import CLASSES, assistant_turns, classify_turn

H, T, CAL = "/hero/q27", "/hero/q27/w506", "/data/q27/challenge/golden/calib"
ARMS = ("uniform", "snap", "probe_mix")
tk = AutoTokenizer.from_pretrained("/data/q27/models/qwen38-27b-bf16")
S, E, TC = (tk.convert_tokens_to_ids(x) for x in ("<|im_start|>", "<|im_end|>", "<tool_call>"))
HEAD = tk.encode("assistant\n", add_special_tokens=False)
one = {}


def pieces(ids):
    out, prev, start = [], "", 0
    for k in range(len(ids)):
        s = tk.decode(ids[start:k + 1], skip_special_tokens=False)
        if s.endswith("�"): out.append(""); continue
        out.append(s[len(prev):]); prev = s
        if k - start > 8: start, prev = k, tk.decode(ids[k:k + 1], skip_special_tokens=False)
    return out


def load(golden, docs, readdir, evalname, key, cluster):
    """-> list of documents: cluster, classes of the scored positions, per arm KL and top-1, teacher top-1; checks the arm's totals against its eval json"""
    m = json.load(open(f"{golden}/kld.json")); D = m["docs"]; off = np.concatenate([[0], np.cumsum([d["tokens"] for d in D])])
    tok = np.memmap(f"{golden}/tokens.i32", np.int32, "r"); new = np.fromfile(f"{golden}/gen.u8.model", np.uint8) > 0
    top = np.memmap(f"{golden}/top.bin", np.dtype([("id", "<i4"), ("lp", "<f4")]), "r", shape=(m["rows"], int(m.get("top", 512))))
    P = {a: np.load(f"{T}/{readdir}/{a}/pos.npz") for a in ARMS}
    ev = {a: {d["i"]: d["kl_sum"] for d in json.load(open(f"{T}/{readdir}/{a}/eval-{evalname}.json"))["docs"]} for a in ARMS}
    out = []
    for i in docs:
        ids = tok[off[i]:off[i + 1]].tolist(); k0 = key(i); j = P["uniform"][f"j_{k0}"]; r = D[i]["row0"] + j - D[i]["score_from"]
        cls = np.full(len(ids), -1)
        for a, b in assistant_turns(ids, S, E, HEAD): cls[a:b] = [CLASSES.index(x) for x in classify_turn(pieces(ids[a:b]))]
        keep = new[r]; t = np.array(top[r]); d = {"c": cluster(i), "cls": cls[j + 1][keep], "ttop": t["id"][np.arange(len(r)), t["lp"].argmax(1)][keep]}
        assert (d["cls"] >= 0).all()
        for a in ARMS:
            assert np.array_equal(P[a][f"j_{k0}"], j)
            kl = P[a][f"kl_{k0}"].astype(np.float64); assert abs(kl.sum() - ev[a][i]) <= 1e-5 * max(ev[a][i], 1), (a, i)
            d["kl_" + a], d["top_" + a] = kl[keep], P[a][f"stop_{k0}"][keep]
        out.append(d)
    return out


def hl(x):
    a, b = np.triu_indices(len(x)); return np.median((x[a] + x[b]) / 2)


def report(title, docs, rng):
    cl = sorted({d["c"] for d in docs}, key=str); n = len(cl); NC = len(CLASSES)
    K = {a: np.zeros((n, NC)) for a in ARMS}; N = np.zeros((n, NC))
    for d in docs:
        g = cl.index(d["c"]); N[g] += np.bincount(d["cls"], minlength=NC)
        for a in ARMS: K[a][g] += np.bincount(d["cls"], d["kl_" + a], minlength=NC)
    boot = [rng.integers(0, n, n) for _ in range(2000)]
    ci = lambda f: np.percentile([f(s) for s in boot], [5, 95], axis=0)
    ratio = lambda a, b, col: (K[a][:, col].sum() / K[b][:, col].sum(), *ci(lambda s: K[a][s][:, col].sum() / K[b][s][:, col].sum()))
    print(f"\n## {title}: {len(docs)} documents ({n} bootstrap units), {int(N.sum())} scored tokens")
    u = K["uniform"]; lo, hi = ci(lambda s: u[s].sum(0) / u[s].sum())
    print("class | tokens | share of uniform KL | KL a token uniform / snap / probe_mix | probe_mix/snap | uniform/snap | top-1 differs from bf16 u / s / p")
    for k, name in enumerate(CLASSES):
        if not N[:, k].sum(): continue
        fl = [sum(int(((d["top_" + a] != d["ttop"]) & (d["cls"] == k)).sum()) for d in docs) for a in ARMS]
        r = [ratio(a, "snap", [k]) for a in ("probe_mix", "uniform")]
        print(f"{name} | {int(N[:, k].sum())} | {u[:, k].sum() / u.sum():.0%} [{lo[k]:.0%}, {hi[k]:.0%}] | " + " / ".join(f"{K[a][:, k].sum() / N[:, k].sum():.4f}" for a in ARMS)
              + " | " + " | ".join(f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for v in r) + " | " + " / ".join(map(str, fl)))
    for a, b in (("probe_mix", "snap"), ("uniform", "snap"), ("probe_mix", "uniform")):
        v = ratio(a, b, list(range(NC))); x, y = K[a].sum(1), K[b].sum(1); lr = np.log(x / y)
        h = (np.exp(hl(lr)), *np.exp(ci(lambda s: hl(lr[s]))))
        infl = (x - x.sum() / y.sum() * y) / x.mean()
        nd = lambda sd, t: int(np.ceil((1.645 * sd / np.log(1 + t)) ** 2))
        print(f"total {a}/{b}: pooled {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}], typical {h[0]:.3f} [{h[1]:.3f}, {h[2]:.3f}]; per-unit sd typical {lr.std(ddof=1):.3f} / pooled {infl.std(ddof=1):.3f}; "
              f"units for 5 %: {nd(infl.std(ddof=1), .05)}-{nd(lr.std(ddof=1), .05)}, for 3 %: {nd(infl.std(ddof=1), .03)}-{nd(lr.std(ddof=1), .03)}")
    if int(N[:, 0].sum()):
        for a in ARMS:
            st = np.array([(d["top_" + a][k] == TC, d["ttop"][k] == TC) for d in docs for k in np.flatnonzero(d["cls"] == 0)])
            print(f"call/answer flips vs bf16, {a}: {int((st[:, 0] != st[:, 1]).sum())} of {len(st)} (bf16 calls at {int(st[:, 1].sum())}; {a} calls where bf16 answers {int((st[:, 0] & ~st[:, 1]).sum())}, answers where bf16 calls {int((~st[:, 0] & st[:, 1]).sum())})")


def main():
    rng = np.random.default_rng(491)
    reg = json.load(open(f"{T}/registry.json"))["packs"]
    tools = [d["i"] for n in ("own-tools-fit1", "own-tools-judge1") for d in reg[n]["docs"]]
    agent = {d["i"]: d["session"] for d in reg["own-agent-fit1"]["docs"][:40]}
    G = f"{H}/queue/ext/gold"
    report("own-tools (model-written)", load(f"{G}/tset2", sorted(tools), "reads-own", "tools", lambda i: f"tset2:{i}", lambda i: i), rng)
    report("own-agent, 40 turns (model-written)", load(f"{G}/tset1", list(agent), "reads-own", "agent", lambda i: f"tset1:{i}", lambda i: agent[i]), rng)
    D = json.load(open(f"{CAL}/kld.json"))["docs"]; F = {}
    for n, f in (("klF", "kl438F"), ("klT", "kl460T")):
        ids = [i for i in json.load(open(f"{H}/w460/w27/slices/{f}.json")) if D[i]["source"] in ("glaive-fc-v2", "hermes-fc", "when2call")]
        F[n] = load(CAL, ids, "reads", n, str, lambda i: i)
        for d, i in zip(F[n], ids): d["src"] = D[i]["source"]
    f = F["klF"] + F["klT"]
    report("foreign glaive + hermes (klF + kl460T)", [d for d in f if d["src"] != "when2call"], rng)
    report("when2call (klF + kl460T)", [d for d in f if d["src"] == "when2call"], rng)


if __name__ == "__main__":
    main()
