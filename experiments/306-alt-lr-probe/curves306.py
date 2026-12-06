#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""curves306.py RUNS_DIR OUT_DIR [--base BASE.eval.json] [--sigma S] (w306) -- the judge reads during training, per arm.

RUNS_DIR/<arm>/judge.jsonl: one record per read {thr, rows, full, docs: [[doc, scored rows, KL sum], ...]} (qad306 --judge-gold). Read at row 0 = the start (the freed
ORIGINAL weight); intermediate reads = the even docs of j217 (tuning half); the reads at row 0 and at the end cover all docs (the odd docs = untuned half).
Per arm and read: KL per scored row (even docs), HL ratio vs the start with the 90 % document bootstrap (tools/mix/robust_paired.py of #274), ratio of means, docs
> 1.5x / > 2x the start's KL (blow-ups). At the end: the same on the odd docs and on all docs, and vs BASE (the release = w298's base.eval.json, all docs).
Writes OUT_DIR/curves.md, curves.json, curves.png (HL ratio and mean KL vs rows, one line per arm)."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("out")
ap.add_argument("--base", default=None); ap.add_argument("--sigma", type=float, default=0.011501375585794449)
ap.add_argument("--robust", default="/workspace/forks/rad-exl3-mix-w274/tools/mix"); ap.add_argument("--arms", default=None)
a = ap.parse_args(); sys.path.insert(0, a.robust)
import robust_paired as RP

def lrof(arm): return float(arm[2:]) if arm.startswith("lr") else None
arms = a.arms.split(",") if a.arms else sorted([x for x in os.listdir(a.runs) if os.path.exists(f"{a.runs}/{x}/judge.jsonl") and x.startswith("lr")], key=lambda x: -lrof(x))
os.makedirs(a.out, exist_ok=True)
base = None
if a.base:
    d = json.load(open(a.base))["docs"]; base = (np.array([x["kl_sum"] for x in d]), np.array([x["rows"] for x in d]))

def rom_wo3(a0, a1):
    """ratio of means without the 3 documents of largest |end - start| KL sum (w298's 'without the top-3 documents')"""
    keep = np.ones(len(a0), bool); keep[np.argsort(-np.abs(a1 - a0))[:3]] = False
    return float(a1[keep].sum() / a0[keep].sum())

def vec(rec, n_all):
    s = np.zeros(n_all); n = np.zeros(n_all); have = np.zeros(n_all, bool)
    for i, r, k in rec["docs"]: s[i] = k; n[i] = r; have[i] = True
    return s, n, have

res = {}; md = []
for arm in arms:
    R = [json.loads(l) for l in open(f"{a.runs}/{arm}/judge.jsonl")]
    R = sorted({r["thr"]: r for r in R}.values(), key=lambda r: r["thr"])
    n_all = max(i for r in R for i, _, _ in r["docs"]) + 1
    s0, n0, h0 = vec(R[0], n_all)
    lr = lrof(arm); rows_out = []
    md += [f"### {arm}: peak weight lr {lr:g} = {lr / a.sigma:.2e} sigma", "", "| rows | step | even-doc KL/row | HL vs start (90 % CI) | ratio of means | RoM w/o top-3 docs | docs > 1.5x / > 2x start | label of the read |", "|---|---|---|---|---|---|---|---|"]
    for r in R:
        s, n, h = vec(r, n_all)
        ok = h & h0 & (n0 > 0)
        ev = ok & (np.arange(n_all) % 2 == 0)
        row = {"rows": r["rows"], "step": r["step"], "full": r["full"]}
        def cmp(m):
            if r["thr"] == 0 or m.sum() < 5: return None
            d = RP.decide(s0[m], s[m], n[m]); ratio = s[m] / s0[m]
            return {"kl": float(s[m].sum() / n[m].sum()), "kl_start": float(s0[m].sum() / n0[m].sum()), "hl": d["hl_ratio"], "hl_ci": d["hl_ci"], "rom": d["ratio_of_means"],
                    "b15": int((ratio > 1.5).sum()), "b2": int((ratio > 2).sum()), "docs": int(m.sum()), "rom_wo3": rom_wo3(s0[m], s[m])}
        row["even"] = cmp(ev) or {"kl": float(s[ev].sum() / n[ev].sum()), "docs": int(ev.sum())}
        if r["full"] and r["thr"] > 0:
            row["odd"] = cmp(ok & (np.arange(n_all) % 2 == 1)); row["all"] = cmp(ok)
        if base is not None and r["full"]:
            sb, nb = base; m = ok & (nb > 0)
            d = RP.decide(sb[m], s[m], nb[m]); row["vs_base"] = {"kl": float(s[m].sum() / n[m].sum()), "kl_base": float(sb[m].sum() / nb[m].sum()), "hl": d["hl_ratio"], "hl_ci": d["hl_ci"], "rom": d["ratio_of_means"]}
        rows_out.append(row)
        e = row["even"]
        if "hl" in e:
            md.append(f"| {int(r['rows']):,} | {r['step']} | {e['kl']:.5f} | {e['hl']:.4f} ({e['hl_ci'][0]:.4f}–{e['hl_ci'][1]:.4f}) | {e['rom']:.4f} | {e['rom_wo3']:.4f} | {e['b15']} / {e['b2']} | even docs ({e['docs']}) |")
        else: md.append(f"| 0 | 0 | {e['kl']:.5f} | 1 | 1 | 1 | – / – | start, even docs ({e['docs']}); all docs {float(s0[h0].sum() / n0[h0].sum()):.5f} |")
    last = rows_out[-1]
    for nm in ("odd", "all"):
        if nm in last and last[nm]:
            e = last[nm]; md.append(f"| **end, {nm} docs ({e['docs']})** | {last['step']} | {e['kl']:.5f} (start {e['kl_start']:.5f}) | {e['hl']:.4f} ({e['hl_ci'][0]:.4f}–{e['hl_ci'][1]:.4f}) | {e['rom']:.4f} | {e['rom_wo3']:.4f} | {e['b15']} / {e['b2']} | {'untuned half, clean' if nm == 'odd' else ''} |")
    if "vs_base" in last:
        e = last["vs_base"]; md.append(f"| end vs BASE (release), all docs | | {e['kl']:.5f} (BASE {e['kl_base']:.5f}) | {e['hl']:.4f} ({e['hl_ci'][0]:.4f}–{e['hl_ci'][1]:.4f}) | {e['rom']:.4f} | | |")
    md.append(""); res[arm] = {"lr": lr, "lr_over_sigma": lr / a.sigma, "reads": rows_out}
json.dump(res, open(f"{a.out}/curves.json", "w"), indent=1); open(f"{a.out}/curves.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for arm, v in res.items():
        rr = [r for r in v["reads"] if "hl" in r["even"]]
        ax[0].plot([r["rows"] / 1e6 for r in rr], [r["even"]["hl"] for r in rr], marker="o", label=f"{arm} ({v['lr_over_sigma']:.1e} σ)")
        ax[1].plot([r["rows"] / 1e6 for r in rr], [r["even"]["rom"] for r in rr], marker="o")
    ax[0].set_title("typical doc (HL) vs start, even docs"); ax[1].set_title("ratio of means vs start, even docs")
    for x in ax: x.axhline(1, color="k", lw=.5); x.set_xlabel("M rows")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{a.out}/curves.png", dpi=110)
except Exception as e: print("no plot:", e)
