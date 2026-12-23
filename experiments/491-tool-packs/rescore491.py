#!/usr/bin/env python3
"""rescore491.py OUT.json (box2, CPU): the stored per-position reads under the old mask (gen.u8) and the corrected one (gen.u8.model): arm / base KL by
group, pooled [90 %] and Hodges-Lehmann of the per-document log ratios [90 %], same documents."""
import collections, glob, json, os, sys
import numpy as np

H, CAL = "/hero/q27", "/data/q27/challenge/golden/calib"
rng = np.random.default_rng(491)
G = {}


def gold(d):
    if d not in G:
        m = json.load(open(f"{d}/kld.json"))
        G[d] = m["docs"], np.fromfile(f"{d}/gen.u8", np.uint8) > 0, np.fromfile(f"{d}/gen.u8.model", np.uint8) > 0
    return G[d]


def group(doc):
    s = str(doc.get("source", doc.get("category", "?"))).split("/")[0]
    if s in ("glaive-fc-v2", "hermes-fc", "when2call") or doc.get("category") == "tools": return "tools"
    if s.startswith(("swe", "nemotron", "agent")) or doc.get("category") == "agentic": return "agentic"
    return "general"


def add(out, golden, i, pos, kl):
    """one document: (group, old sum, new sum, old rows, new rows)"""
    docs, old, new = gold(golden); d = docs[i]; r = d["row0"] + pos - d["score_from"]
    assert old[r].all()
    out[(golden, i)] = (group(d), float(kl.sum()), float(kl[new[r]].sum()), len(r), int(new[r].sum()))


def mine(arm):
    out = {}
    z = np.load(f"{H}/w506/reads/{arm}/pos.npz")
    for k in z.files:
        if k.startswith("j_"): add(out, CAL, int(k[2:]), z[k], z["kl_" + k[2:]].astype(np.float64))
    return out


def w464(arm):
    out = {}
    for f in sorted(glob.glob(f"{H}/w464/w27/pos/{arm}/*.npz")):
        n = os.path.basename(f)[:-4]; g = json.load(open(f.replace(n + ".npz", f"eval-{n}.json")))["golden"]
        z = np.load(f); doc, pos, kl = z["doc"], z["pos"], z["kl"].astype(np.float64)
        for i in np.unique(doc):
            s = doc == i; add(out, g, int(i), pos[s], kl[s])
    return out


def w500(arm):
    out = {}
    for s in ("A27", "L27"):
        f = f"{H}/w500/reads/{arm}.{s}.rows.npy"
        if not os.path.exists(f): continue
        g = f"{H}/w500/slices/{s}"; docs, old, _ = gold(g); x = np.load(f).astype(np.float64); assert len(x) == old.sum()
        at = 0
        for i, d in enumerate(docs):
            j = np.arange(d["score_from"], d["tokens"] - 1); j = j[old[d["row0"] + j - d["score_from"]]]
            if len(j): add(out, g, i, j, x[at:at + len(j)]); at += len(j)
        assert at == len(x)
    return out


def hl(r):
    a, b = np.triu_indices(len(r)); return np.median((r[a] + r[b]) / 2)


def stat(x, y, B=1000):
    n = len(x); r = np.log(x / y); P, T = [], []
    for _ in range(B):
        s = rng.integers(0, n, n); P.append(x[s].sum() / y[s].sum())
    for _ in range(B if n <= 200 else 300):
        s = rng.integers(0, n, n); T.append(np.exp(hl(r[s])))
    return [x.sum() / y.sum(), *np.percentile(P, [5, 95]), np.exp(hl(r)), *np.percentile(T, [5, 95])]


def main():
    res = []
    for study, load, base, arms in (("w460 T4 (klF+kl460T)", mine, "snap", ["probe_mix", "uniform"]), ("w460 T4 (klF+kl460T)", mine, "uniform", ["snap", "probe_mix"]),
                                    ("w464 27B recipes", w464, "root", ["r13g05", "root-swj-g050", "root-s1", "root-s2", "r13g00"]), ("w464 27B seed 1", w464, "root-s1", ["s1-r13g05"]),
                                    ("w500 27B loop", w500, "root", ["r13g05", "w460stack"])):
        B = load(base)
        for arm in arms:
            A = load(arm); keys = [k for k in A if k in B]
            if not keys: continue
            for g in ("general", "tools", "agentic", "all"):
                K = [k for k in keys if g in ("all", B[k][0])]
                if not K: continue
                row = {"study": study, "arm": arm, "base": base, "group": g, "docs": len(K), "rows_old": sum(B[k][3] for k in K), "rows_new": sum(B[k][4] for k in K),
                       "kl_share_dropped": 1 - sum(B[k][2] for k in K) / sum(B[k][1] for k in K)}
                for n, c in (("old", 1), ("new", 2)):
                    row[n] = stat(np.array([max(A[k][c], 1e-9) for k in K]), np.array([max(B[k][c], 1e-9) for k in K]))
                res.append(row)
                f = lambda v: f"pooled {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] HL {v[3]:.3f} [{v[4]:.3f}, {v[5]:.3f}]"
                side = lambda v, a: 1 if v[a + 1] > 1 else -1 if v[a + 2] < 1 else 0
                flip = [n for n, a in (("pooled", 0), ("HL", 3)) if side(row["old"], a) != side(row["new"], a)]
                print(f"{study} | {arm} / {base} | {g} ({len(K)} docs, rows -{1 - row['rows_new'] / row['rows_old']:.1%}, base KL -{row['kl_share_dropped']:.1%}) | old {f(row['old'])} | new {f(row['new'])}" + (f" | CHANGES: {','.join(flip)}" if flip else ""), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
