#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""screen347.py RUNS_ROOT FV_RUN ARM [ARM ...] [--json OUT] (w347, box2 CPU) -- per guard arm: the 64-doc monitor at each fixed-eval step vs step 0 (median doc
ratio, docs worse, mean KL ratio; the w347 screen at step 50), the bitwise-prefix check vs FV (first step whose train_kl or gnorm differs from FV's), spike skips /
G5 rollbacks / G2 caps with their steps, and for every skipped / rolled-back step the training segments ranked by mean KL (golden:doc, tokens, rows) from
seg347.jsonl (ids stay on box2)."""
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("fv"); ap.add_argument("arms", nargs="+"); ap.add_argument("--json", default=None); ap.add_argument("--top", type=int, default=4)
x = ap.parse_args()


def jl(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def mon(run):
    R = jl(f"{run}/fixed.jsonl"); z = [r for r in R if r["step"] == 0]
    if not z: return []
    s0 = z[-1]["sums"]; out = {}
    for r in R:
        rat = np.array([b / a for a, b in zip(s0, r["sums"]) if a > 0])
        out[r["step"]] = {"step": r["step"], "median": float(np.median(rat)), "worse": int((rat > 1).sum()), "docs": len(rat), "mean_kl_ratio": sum(r["sums"]) / sum(s0)}
    return [out[k] for k in sorted(out)]


def steps(run): return {r["step"]: r for r in jl(f"{run}/train.jsonl") if r.get("what") == "main"}


FV = steps(x.fv); res = {}
for arm in x.arms:
    run = f"{x.root}/{arm}"; T = steps(run); S = jl(f"{run}/spike.jsonl"); G = jl(f"{run}/step347.jsonl"); SEG = jl(f"{run}/seg347.jsonl")
    first = None
    for s in sorted(T):
        if s not in FV: break
        if T[s]["train_kl"] != FV[s]["train_kl"] or T[s].get("gnorm") != FV[s].get("gnorm"): first = s; break
    skips = [r["step"] for r in S if r.get("skip")]
    rb = [r for r in G if "rollback_to_before_step" in r or r.get("rollback", 0) is None]
    caps = [(r["step"], r["capped"]) for r in G if r.get("capped")]
    ratios = [r["ratio"] for r in G if "ratio" in r]
    spike_docs = {}
    for st in sorted(set(skips)):
        segs = sorted((s for s in SEG if s["step"] == st and s["rows"]), key=lambda s: -s["kl"] / s["rows"])[:x.top]
        spike_docs[st] = [f'{s["g"]}:{s["i"]} {s["a"]}-{s["b"]} rows {s["rows"]} mean KL {s["kl"] / s["rows"]:.4f}' for s in segs]
    res[arm] = {"last_step": max(T) if T else 0, "monitor": mon(run), "first_diff_vs_FV": first, "identical_steps_vs_FV": (first - 1) if first else len([s for s in T if s in FV]),
                "spike_skips": skips, "rollbacks": rb, "caps": caps, "n_caps": len(caps),
                "step_ratio_median": [float(np.median([r[j] for r in ratios])) for j in range(len(ratios[0]))] if ratios else None,
                "step_ratio_max": [float(max(r[j] for r in ratios)) for j in range(len(ratios[0]))] if ratios else None,
                "clip_doc_events": sum(T[s].get("clip_doc") or 0 for s in T), "spike_docs": spike_docs,
                "screen": json.load(open(f"{run}/SCREEN.json")) if os.path.exists(f"{run}/SCREEN.json") else None, "abort": open(f"{run}/ABORT").read().strip() if os.path.exists(f"{run}/ABORT") else None}
    r = res[arm]
    print(f"== {arm}: last step {r['last_step']}, identical to FV through step {r['identical_steps_vs_FV']} (first diff {first}); skips {skips}; rollbacks {[z.get('step') for z in rb]}; "
          f"caps {len(caps)}; clip-doc events {r['clip_doc_events']}; screen {r['screen']}; abort {r['abort']}")
    for m in r["monitor"]: print(f"   monitor step {m['step']}: median {m['median']:.4f}, worse {m['worse']} / {m['docs']}, mean KL ratio {m['mean_kl_ratio']:.4f}")
    if ratios: print(f"   step ratio median {['%.2e' % v for v in r['step_ratio_median']]}, max {['%.2e' % v for v in r['step_ratio_max']]}")
    for st, l in spike_docs.items(): print(f"   spike step {st}: " + " | ".join(l))
if x.json: json.dump(res, open(x.json, "w"), indent=1)
