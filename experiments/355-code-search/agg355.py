#!/usr/bin/env python3
"""agg355.py (w355) -- the search's report: coverage, calibration, screens, finals with paired CIs, the per-(K, L) frontier,
dominance verdicts (pre-registered rule, README) and the smallest 2-3-code sets.

    python3 agg355.py --root DIR [--times gpu.jsonl] [--out report.md] [--json frontier.json]

--times: the GPU bench's JSONL (gpu/run_bench.sh; one line per (spec, bench, K) with "us"); without it the frontier is in
(K_eff, VALU model) and every dominance verdict reads "time pending".
K_eff differences are paired on the same tiles: dK = -log4(sum D_code / sum D_mad) over the tiles, 90 % CI from a tile
bootstrap (2,000 resamples). B2 = seed 777, 4,096 tiles, the scale chosen on B1's selection tiles (never on seed 777).
"""
import argparse, glob, json, math, os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search355 import read_tsv, read_jsonl, best_keff, struct_key, valu_of, lds_of, words_of, MAD

BENCHES = ["c1", "c8", "prefill", "moe"]


def boot_dk(Dc, Dm, n=2000, seed=0):
    Dc, Dm = np.asarray(Dc), np.asarray(Dm); r = np.random.RandomState(seed); m = len(Dc)
    pt = -math.log(Dc.sum() / Dm.sum()) / math.log(4)
    idx = r.randint(0, m, (n, m)); bs = -np.log(Dc[idx].sum(1) / Dm[idx].sum(1)) / math.log(4)
    return pt, float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def load_tile_D(prefix_glob):
    """{(spec, K, L, enc, B, scale): {first_tile: array}} from keff outputs with dtile=1"""
    out = {}
    for jf in glob.glob(prefix_glob + ".jsonl"):
        df = jf[:-6] + ".D.f64"
        if not os.path.exists(df): continue
        D = np.fromfile(df); off = 0
        for r in read_jsonl(jf):
            if "res" not in r: continue
            nt, ns = r["nt"], len(r["res"])
            blk = D[off:off + nt * ns].reshape(ns, nt); off += nt * ns
            for qi, rr in enumerate(r["res"]):
                key = (r["code"], float(r["K"]), r["L"], r["enc"], r["B"], round(rr["scale"], 5))
                out.setdefault(key, {})[r["first"]] = blk[qi]
    return {k: np.concatenate([v[f] for f in sorted(v)]) for k, v in out.items()}


def label(spec, refs):
    for n, d in refs.items():
        if spec in d.values(): return n
    return spec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--times", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--json", default=None); a = ap.parse_args()
    R = a.root; cfg = json.load(open(os.path.join(R, "cfg.used.json"))); refs = cfg["refs"]
    L = []
    w = L.append

    # ---------------- coverage (stage A)
    w("# w355 code search report\n")
    st = {}
    grid = {}
    try:
        import subprocess
        sa = [os.path.join(R, "cs355"), "structs", f"cap={cfg['cap']}"]
        if cfg.get("family") == "run2":   # w359
            sa = [os.path.join(R, "cs355"), "structs", "family=run2", f"valu={cfg['valu_max']}", f"opcap={cfg['opcap']}", f"opcap4={cfg['opcap4']}",
                  f"opcap_lut={cfg['opcap_lut']}", f"v2={int(cfg['v2'])}", f"v4={int(cfg['v4'])}"]
        for l in subprocess.run(sa, capture_output=True, text=True).stdout.splitlines():
            f = l.split("\t"); grid[f[0]] = (int(f[1]), float(f[2]))
    except OSError: pass
    nA = 0
    for f in glob.glob(os.path.join(R, "A", "*.tsv")):
        for r in read_tsv(f):
            d = st.setdefault(r["struct"], {"n": 0, "keys": set(), "best_s1": -9})
            d["n"] += 1; d["keys"].add(r["dkey"]); nA += 1
    w(f"## Stage A coverage\n\n{nA:,} candidates over {len(st)} structures (cap {cfg['cap']} extra VALU). Discrete grid = shifts / bits / masks / "
      "selectors / table styles (mixed radix, swept exhaustively when it is no larger than n_A); multipliers, addends and PERM tables are drawn "
      "at random (2^24-2^56 values a structure: covered only by sampling -- mad is at the random-table bound there, #262).\n")
    w("| structure | extra VALU | candidates | distinct grid points | grid size | grid covered |")
    w("|---|---|---|---|---|---|")
    for sid in sorted(st, key=lambda s: (grid.get(s, (9, 0))[0], s)):
        g = grid.get(sid, (float("nan"), float("nan")))
        w(f"| {sid} | {g[0]} | {st[sid]['n']} | {len(st[sid]['keys'])} | {g[1]:.3g} | {100 * len(st[sid]['keys']) / g[1]:.3g} % |")

    # ---------------- calibration
    pj = os.path.join(R, "predictor.json")
    if os.path.exists(pj):
        p = json.load(open(pj)); w("\n## Stage-A predictor (ridge on stage-A metrics; fitted on half the calibration rows, judged on the other half)\n")
        w("| K | rows | R² (test half) | Spearman (test half) | share of the test half's top 5 % kept by the predictor's top 50 % |"); w("|---|---|---|---|---|")
        for K, d in p.items(): w(f"| {K} | {d['n']} | {d['r2_test']:.3f} | {d['spearman_test']:.3f} | {d['top5pct_kept_by_top50pct']:.2f} |")

    # ---------------- B0 / LS screens
    b0 = {}
    for f in glob.glob(os.path.join(R, "B0", "*.jsonl")) + glob.glob(os.path.join(R, "LS", "*.jsonl")):
        src = os.path.basename(f).split(".")[0]
        for r in read_jsonl(f):
            if "res" in r: b0[(r["code"], float(r["K"]))] = (best_keff(r)[0], src)
    madb0 = {K: b0[(MAD, float(K))][0] for K in cfg["B0_K"] if (MAD, float(K)) in b0}
    if madb0:
        w(f"\n## B0 screen (seed 555 tiles 0..{cfg['B0_nt'] - 1}, K {cfg['B0_K']}, best of a 3-point scale parabola; paired dK vs mad, SE ~0.004 bit at 64 tiles)\n")
        sk = {}
        for (s, K), (k, src) in b0.items():
            if K in madb0 and not s.startswith("ref=") and s != MAD: sk.setdefault(struct_key(s), []).append((k - madb0[K], K, s, src))
        w("| structure | screened (spec x K) | best dK K2 | best dK K4 | share with dK > 0 |"); w("|---|---|---|---|---|")
        for sid in sorted(sk):
            v = sk[sid]; b2 = max([x[0] for x in v if x[1] == 2.0], default=float("nan")); b4 = max([x[0] for x in v if x[1] == 4.0], default=float("nan"))
            w(f"| {sid} | {len(v)} | {b2:+.4f} | {b4:+.4f} | {np.mean([x[0] > 0 for x in v]):.2f} |")
        ctrl = os.path.join(R, "lists", "B0_control.txt")
        if os.path.exists(ctrl):
            cs = set(l.strip() for l in open(ctrl)); allv = [(k - madb0[K], s) for (s, K), (k, src) in b0.items() if K in madb0 and src == "main"]
            if allv:
                thr = np.quantile([x[0] for x in allv], 0.99)
                w(f"\nControl check: of the main B0 rows in the top 1 % (dK ≥ {thr:+.4f}), {sum(1 for x in allv if x[0] >= thr and x[1] in cs)} of "
                  f"{sum(1 for x in allv if x[0] >= thr)} came from the random control share ({cfg['control_share']:.0%} of the set): the predictor's miss rate.")

    # ---------------- B1
    b1 = {}
    for f in glob.glob(os.path.join(R, "B1", "*.jsonl")):
        for r in read_jsonl(f):
            if "res" in r: b1[(r["code"], float(r["K"]))] = best_keff(r)
    madb1 = {float(K): b1[(MAD, float(K))][0] for K in cfg["B1_K"] if (MAD, float(K)) in b1}
    if madb1:
        w(f"\n## B1 (seed 555 tiles {cfg['B1_first']}..{cfg['B1_first'] + cfg['B1_nt'] - 1}: the selection set; scale = parabola over {cfg['B1_rel']} x the rate's centre)\n")
        w("| K | mad K_eff | best dK (code) | best dK at VALU ≤ 4.25 | best dK at VALU ≤ 5.25 | refs dK |"); w("|---|---|---|---|---|---|")
        for K in sorted(madb1):
            rows = [(v[0] - madb1[K], s) for (s, kk), v in b1.items() if kk == K and s != MAD and not s.startswith("ref=")]
            def best(pred):
                c = [x for x in rows if pred(valu_of(x[1]))]; return max(c) if c else (float("nan"), "-")
            b = best(lambda v: True); b425 = best(lambda v: v <= 4.25); b525 = best(lambda v: v <= 5.25)
            rf = ", ".join(f"{label(s, refs)} {v[0] - madb1[K]:+.4f}" for (s, kk), v in b1.items() if kk == K and s.startswith("ref="))
            w(f"| {K} | {madb1[K]:.4f} | {b[0]:+.4f} (`{b[1]}`) | {b425[0]:+.4f} | {b525[0]:+.4f} | {rf} |")
        if cfg.get("family") == "run2":   # w359: best a family (V, one / several words, LUT) and rate
            def fam(sp):
                V = sp.split(";")[0][2:]
                return f"V{V} LUT" if ";t=lut" in sp else f"V{V} W{words_of(sp)}"
            fams = sorted(set(fam(sp) for (sp, kk) in b1 if not sp.startswith("ref=") and sp != MAD))
            w("\nBest B1 dK vs mad a family (VALU a weight, LDS reads a weight in brackets):\n")
            w("| K | " + " | ".join(fams) + " |"); w("|---|" + "---|" * len(fams))
            for K in sorted(madb1):
                cells = []
                for fm in fams:
                    c = [(v[0] - madb1[K], sp) for (sp, kk), v in b1.items() if kk == K and not sp.startswith("ref=") and sp != MAD and fam(sp) == fm]
                    if not c: cells.append("–"); continue
                    d, sp = max(c); cells.append(f"{d:+.4f} ({valu_of(sp):.2f}{', %.2f LDS' % lds_of(sp) if lds_of(sp) else ''})")
                w(f"| {K} | " + " | ".join(cells) + " |")

    # ---------------- B2 finals (paired, per-tile)
    D2 = load_tile_D(os.path.join(R, "B2", "*"))
    fin = {}
    madD = {}
    for (s, K, Lw, enc, B, sc), arr in D2.items():
        if s == MAD: madD[K] = arr
    times = {}
    if a.times and os.path.exists(a.times):
        for r in read_jsonl(a.times): times[(r["spec"], r["bench"], float(r["K"]), r["shape"])] = r["us"]
    def ratios(s, K):
        """{(bench, shape): time / mad's time} at rate K, or None unless every (bench, shape) mad has is measured for s"""
        keys = [k for k in times if k[0] == MAD and k[2] == K]
        if not keys or any((s, b, K, sh) not in times for _, b, _, sh in keys): return None
        return {(b, sh): times[(s, b, K, sh)] / times[(MAD, b, K, sh)] for _, b, _, sh in keys}
    if madD:
        w("\n## B2 finals (seed 777, 4,096 tiles; paired dK vs mad L16 [90 % CI]); VALU = hand count a weight (GEMV c1)\n")
        w("| code | VALU | " + " | ".join(f"K{K:g}" for K in sorted(madD)) + " |"); w("|---|---|" + "---|" * len(madD))
        for s in sorted(set(k[0] for k in D2), key=lambda s: (s.startswith("ref="), s)):
            cells = []
            for K in sorted(madD):
                arrs = [v for k, v in D2.items() if k[0] == s and k[1] == K]
                if not arrs or len(arrs[0]) != len(madD[K]): cells.append("–"); continue
                pt, lo, hi = boot_dk(arrs[0], madD[K]); fin[(s, K)] = (pt, lo, hi); cells.append(f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            w(f"| `{label(s, refs)}` | {valu_of(s):.2f} | " + " | ".join(cells) + " |")
        w(f"\nmad L16 absolute K_eff (B2 tiles): " + ", ".join(f"K{K:g} {-math.log(madD[K].mean()) / math.log(4):.4f}" for K in sorted(madD)))

    # ---------------- frontier + dominance
    if fin:
        w("\n## Frontier per rate (L16): codes not beaten on both K_eff and cost; dominance by the pre-registered rule\n")
        w("Rule (README): at a rate, a code dominates mad if (a) dK ≥ 0 (CI) and every measured time ≤ mad, or (b) dK > +0.01 at ≤ 1.02× mad's time "
          "on every bench, or (c) every time ≤ 0.9× mad at dK ≥ −0.002. dK judged on the B2 lower CI bound for (a) / (b), the point for (c).\n")
        front = {}
        for K in sorted(madD):
            rows = [(s, fin[(s, K)]) for s in set(k[0] for k in fin) if (s, K) in fin and not s.startswith("ref=")]
            def cost(s):
                r = ratios(s, K)
                if r: return max(r.values()), "time"
                return valu_of(s) / 4.25, "valu"
            pts = sorted(((cost(s)[0], -v[0], s, v) for s, v in rows))
            fr, best = [], -1e9
            for c, nk, s, v in pts:
                if -nk > best: fr.append((s, c, v)); best = -nk
            front[K] = fr
            w(f"**K{K:g}**")
            for s, c, v in fr:
                ct, kind = cost(s)
                if kind == "time":
                    r = ratios(s, K); mx = max(r.values())
                    dom = (v[1] >= 0 and mx <= 1.0) or (v[1] > 0.01 and mx <= 1.02) or (mx <= 0.9 and v[0] >= -0.002)
                    verdict = "DOMINATES mad" if dom else "no"
                    per = {}
                    for (b, sh), x in r.items(): per[b] = max(per.get(b, 0), x)
                    tdesc = "worst time ratio a bench: " + ", ".join(f"{b} ×{per[b]:.3f}" for b in BENCHES if b in per)
                else:
                    verdict = "time pending"; tdesc = f"VALU ×{ct:.2f}"
                w(f"- `{s}`: dK {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; {tdesc}; {verdict}")
        # smallest 2-3-code sets: per rate the best member within cost <= mad (time if measured, else VALU), objective = sum over rates of max(0, dK)
        allc = sorted(set(s for K in front for s, _, _ in front[K]))
        def ok(s, K):
            r = ratios(s, K)
            if r: return max(r.values()) <= 1.02
            return valu_of(s) <= 4.25
        def gain(S): return sum(max([0.0] + [fin[(s, K)][0] for s in S if (s, K) in fin and ok(s, K)]) for K in madD)
        full = gain(allc) if allc else 0
        w(f"\n**Smallest code sets** (cost ≤ mad: time ×1.02 if measured, else VALU ≤ 4.25; objective Σ over rates of the best dK ≥ 0); all frontier codes: {full:.4f}")
        for n in (1, 2, 3):
            if len(allc) < n: break
            best = max(itertools.combinations(allc, n), key=gain)
            w(f"- {n}: {gain(best):.4f} ({100 * gain(best) / full if full > 0 else 0:.0f} %): " + "; ".join(f"`{s}`" for s in best))
        if a.json: json.dump({str(K): [{"spec": s, "cost": c, "dK": v} for s, c, v in fr] for K, fr in front.items()}, open(a.json, "w"), indent=1)

    # ---------------- LX (L20 exact, L24 beam)
    DX = load_tile_D(os.path.join(R, "LX", "*"))
    if DX:
        sel = {}
        for f in glob.glob(os.path.join(R, "LX", "*.sel.*.jsonl")):
            for r in read_jsonl(f):
                if "res" in r: i = int(np.argmax([x["keff"] for x in r["res"]])); sel[(r["code"], float(r["K"]))] = round(r["res"][i]["scale"], 5)
        w("\n## Window L (seed 777): dK vs mad L16 on the same tiles; L20 exact (scale picked on 128 seed-555 tiles), L24 beam (B = "
          f"{cfg['L24_B']}, the L16 scale); encode cost = window evaluations a weight vs mad L16 exact (2^17)\n")
        w("| code | K | L | enc | dK vs mad L16 [90 % CI] | dK vs mad same L | evals × mad L16 |"); w("|---|---|---|---|---|---|---|")
        madx = {}
        for (s, K, Lw, enc, B, sc), arr in DX.items():
            if s == MAD and (enc == "beam" or sel.get((s, K)) == sc): madx[(K, Lw)] = arr
        for (s, K, Lw, enc, B, sc), arr in sorted(DX.items(), key=lambda t: (t[0][1], t[0][2], t[0][0])):
            if enc == "exact" and sel.get((s, K)) != sc: continue
            m16 = madD.get(K)
            if m16 is None: continue
            n = len(arr); pt, lo, hi = boot_dk(arr, m16[:n])
            mx = madx.get((K, Lw)); same = f"{boot_dk(arr, mx[:n])[0]:+.4f}" if mx is not None and len(mx) >= n else "–"
            ev = (2 ** Lw * 2 / 2 ** 17) if enc == "exact" else float("nan")
            w(f"| `{label(s, refs)}` | {K:g} | {Lw} | {enc}{'' if enc == 'exact' else ' ' + str(B)} | {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] | {same} | {ev:.0f} |")
        w("\nL > 16 is NOT decode-identical as shipped (w277, #270): exl3i / ktqi read 16-bit states and the record has no L field -> needs the format's L field and kernel support.")

    txt = "\n".join(L) + "\n"
    if a.out: open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
