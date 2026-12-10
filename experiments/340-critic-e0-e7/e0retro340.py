#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""e0retro340.py (w340, critic E0; CPU, seconds) -> /data/q27/w340/e0/retro.json + arms.tsv + reads.tsv

The trainers' in-training fixed eval (fixed.jsonl: per-document KL sums on 22 held-out calib qad-pool documents, first 2,048 tokens, every 25 steps; step 0 = the freed
tensors at their bf16 original) as a round monitor, calibrated against each arm's F-CX A read (paired per-document HL + 90 % document bootstrap, robust_paired):
 (a) Spearman of the monitor's median document ratio (end / step 0; also step 25 / 50) vs log HL of the arm's re-encoded read against the arm's own START level
     (singles / joints: the shipped trunk; W arms: the -ctl read = the same bf16 window untrained; S arms: the first tensor's re-encoded level, read as w316 / w323 <tag>-rq; w326 r02: r01's read), and vs the dense
     read (-dense) where one exists; sign agreement on every arm whose HL CI excludes 1. Pass rule (critic, written before): rho >= 0.6 on >= 40 arms with sign agreement
     on every CI-excluding arm.
 (b) the abort rule "median doc ratio > 1.02 and >= 14 / 22 docs worse at step 25 or 50", replayed: false aborts = flagged arms whose F-CX A HL CI upper < 0.99;
     pass: 0 false aborts and r02 caught.
 (c) every FTR rq read on F-CX A (vs the shipped trunk): pooled ratio, pooled minus the 4 watched docs (cx 33 / 37 / 46 / 49), per-source medians (wildchat, oasst2, aya).
 (d) per-assistant-turn slope on LC rows: needs per-position LC rows; reported as not available when no read kept them.
Monitor statistics also over the 19 non-wildchat fixed-eval documents (the critic's convention)."""
import glob, json, os, sys
import numpy as np

Q = "/data/q27"; OUT = f"{Q}/w340/e0"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, f"{Q}/w323/code/experiments/323-break-queue"); import robust_paired as rp  # noqa: E402
CAL = json.load(open(f"{Q}/challenge/golden/calib/kld.json"))["docs"]
CX = json.load(open(f"{Q}/pools314/cx/golden/kld.json"))["docs"]
WATCH = (33, 37, 46, 49)


def rd(d, s="cxA"):
    p = f"{d}/eval-{s}.json"
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0} if os.path.exists(p) else None


def hl(a, b):
    ks = sorted(set(a) & set(b)); A = np.array([a[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); N = np.array([a[k][1] for k in ks])
    c = rp.compare(A, B, N); return {"hl": c["ratio"], "ci": list(c["ci"]), "docs": len(ks)}


def level_read(level):
    """the cxA read of a level (the start level of an S arm)"""
    lv = level.replace("/hero/", "/data/")
    if lv.rstrip("/").endswith("w214/lv/2.50/trunk"): return f"{Q}/w323/reads/base2.50"
    if lv.rstrip("/").endswith("w214/lv/4.00/trunk"): return f"{Q}/w323/reads/base4.00"
    if "/w306/runs/lr1e-4/" in lv: return f"{Q}/w316/reads/down44-rq"
    for w in ("w316", "w323"):
        if f"/{w}/runs/" in lv:
            t = lv.split(f"/{w}/runs/")[1].split("/")[0]; return f"{Q}/{w}/reads/{t}-rq"
    return None


def monitor(run):
    fx = [json.loads(l) for l in open(f"{run}/fixed.jsonl")]            # "main" every 25 steps, then the final checkpoint's ("ckpt 2e+06") = the end
    docs = json.load(open(f"{run}/fixed-eval-docs.json")); wc = np.array([CAL[i]["source"] == "wildchat" for i in docs])
    s0 = np.array(fx[0]["sums"]); out = {"steps": [z["step"] for z in fx], "n_docs": len(docs), "n_wildchat": int(wc.sum())}

    def at(z):
        r = np.array(z["sums"]) / s0
        return {"med": float(np.median(r)), "med_nonwc": float(np.median(r[~wc])), "worse": int((r > 1).sum()), "max": float(r.max()), "mean_kl_ratio": z["kl"] / fx[0]["kl"]}
    for st in (25, 50):
        z = [x for x in fx if x["step"] == st and x.get("what", "main") == "main"]
        if z: out[f"s{st}"] = at(z[0])
    out["end"] = at(fx[-1]); out["end_step"] = fx[-1]["step"]
    return out


arms = []
for run in sorted(glob.glob(f"{Q}/w316/runs/*/")):
    t = run.rstrip("/").split("/")[-1]
    arms.append({"arm": f"w316/{t}", "run": run, "start": f"{Q}/w323/reads/base2.50", "rq": f"{Q}/w316/reads/{t}-rq", "dense": f"{Q}/w316/reads/{t}-dense", "kind": "single"})
for run in sorted(glob.glob(f"{Q}/w323/runs/*/")):
    if not os.path.exists(f"{run}/arm.json") or not os.path.exists(f"{run}/fixed.jsonl"): continue
    a = json.load(open(f"{run}/arm.json")); n = a["name"]
    kind = n.split("-")[0] if n[:2] in ("J-", "S-", "W-", "N-", "k4", "s1", "C-") else "single"
    st = f"{Q}/w323/reads/{n}-ctl" if a.get("bf16_layers") else level_read(a["level"])     # W arms: the same bf16 window, untrained (-ctl)
    arms.append({"arm": f"w323/{n}", "run": run, "start": st, "rq": f"{Q}/w323/reads/{n}-rq", "dense": f"{Q}/w323/reads/{n}-dense", "kind": kind, "size": a["size"]})
for k, st in ((1, f"{Q}/w323/reads/base2.50"), (2, f"{Q}/w326/pass1/reads/r01")):
    arms.append({"arm": f"w326/r0{k}", "run": f"{Q}/w326/pass1/r0{k}/train", "start": st, "rq": f"{Q}/w326/pass1/reads/r0{k}", "dense": None, "kind": "grid"})

rows = []
for A in arms:
    if not os.path.exists(f"{A['run']}/fixed.jsonl"): continue
    m = monitor(A["run"]); r = dict(A, monitor=m)
    base = rd(A["start"]) if A["start"] else None
    if base and rd(A["rq"]): r["rq_hl"] = hl(base, rd(A["rq"]))
    if base and A["dense"] and rd(A["dense"]): r["dense_hl"] = hl(base, rd(A["dense"]))
    rows.append(r)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


res = {"arms": len(rows)}
for which in ("rq_hl", "dense_hl"):
    for st in ("end", "s25", "s50"):
        for stat in ("med", "med_nonwc"):
            ok = [r for r in rows if which in r and st in r["monitor"]]
            if len(ok) < 5: continue
            x = [r["monitor"][st][stat] for r in ok]; y = [np.log(r[which]["hl"]) for r in ok]
            sig = [r for r in ok if r[which]["ci"][1] < 1 or r[which]["ci"][0] > 1]
            agree = [r for r in sig if (r["monitor"][st][stat] < 1) == (r[which]["hl"] < 1)]
            res[f"{which}/{st}/{stat}"] = {"n": len(ok), "rho": spearman(x, y), "ci_excl_1": len(sig), "sign_agree": len(agree),
                                           "disagree": [r["arm"] for r in sig if r not in agree]}
# (b) abort rule
ab = []
for r in rows:
    m = r["monitor"]; fired = [st for st in ("s25", "s50") if st in m and m[st]["med"] > 1.02 and m[st]["worse"] >= 14]
    ab.append({"arm": r["arm"], "fired": fired, "rq_hl": r.get("rq_hl")})
false = [x["arm"] for x in ab if x["fired"] and x["rq_hl"] and x["rq_hl"]["ci"][1] < 0.99]
res["abort"] = {"fired": [x["arm"] for x in ab if x["fired"]], "false_aborts": false, "r02_caught": any(x["arm"] == "w326/r02" and x["fired"] for x in ab),
                "n_clear_wins": sum(1 for x in ab if x["rq_hl"] and x["rq_hl"]["ci"][1] < 0.99)}
res["abort"]["pass"] = not false and res["abort"]["r02_caught"]
# (c) per-source / pooled-minus-watched columns, every rq read vs the shipped trunk
base = rd(f"{Q}/w323/reads/base2.50"); cols = []
for d in sorted(set(glob.glob(f"{Q}/w316/reads/*-rq") + glob.glob(f"{Q}/w323/reads/*-rq") + [f"{Q}/w326/pass1/reads/r01", f"{Q}/w326/pass1/reads/r02"])):
    b = rd(d)
    if not b: continue
    lvl = json.load(open(f"{d}/eval-cxA.json")).get("level", "")
    if "/4.00/" in lvl: continue
    ks = sorted(set(base) & set(b)); A = np.array([base[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); r = B / A
    keep = np.array([k not in WATCH for k in ks]); src = [CX[k]["source"] for k in ks]
    c = {"read": d.replace(f"{Q}/", ""), "hl": hl(base, b)["hl"], "pooled": float(B.sum() / A.sum()), "pooled_wo_watch": float(B[keep].sum() / A[keep].sum())}
    for s in ("wildchat", "oasst2", "aya_dataset"):
        sel = np.array([x == s for x in src]); c[f"med_{s}"] = float(np.median(r[sel])) if sel.any() else None
    cols.append(c)
res["d_lc_rows"] = "not available: no LC read kept per-position rows (eval-lc*.json hold per-document sums only); needs a read with row output (critic P-2)"
json.dump({"summary": res, "arms": rows, "abort": ab, "columns": cols}, open(f"{OUT}/retro.json", "w"), indent=1)
with open(f"{OUT}/arms.tsv", "w") as f:
    f.write("arm\tkind\tend_step\tmon_med_end\tmon_med_nonwc_end\tworse_end\tmon_med_s25\tworse_s25\tmon_med_s50\tworse_s50\trq_hl\trq_lo\trq_hi\tdense_hl\tstart\n")
    for r in rows:
        m = r["monitor"]; g = lambda st, k: (f"{m[st][k]:.4f}" if isinstance(m[st][k], float) else str(m[st][k])) if st in m else ""
        q = r.get("rq_hl"); dd = r.get("dense_hl")
        f.write("\t".join([r["arm"], r["kind"], str(m["end_step"]), g("end", "med"), g("end", "med_nonwc"), g("end", "worse"), g("s25", "med"), g("s25", "worse"),
                           g("s50", "med"), g("s50", "worse"), f"{q['hl']:.4f}" if q else "", f"{q['ci'][0]:.4f}" if q else "", f"{q['ci'][1]:.4f}" if q else "",
                           f"{dd['hl']:.4f}" if dd else "", (r["start"] or "").replace(f"{Q}/", "")]) + "\n")
with open(f"{OUT}/reads.tsv", "w") as f:
    f.write("read\thl\tpooled\tpooled_wo_watch\tmed_wildchat\tmed_oasst2\tmed_aya\n")
    for c in cols:
        f.write("\t".join([c["read"]] + [("" if c[k] is None else f"{c[k]:.4f}") for k in ("hl", "pooled", "pooled_wo_watch", "med_wildchat", "med_oasst2", "med_aya_dataset")]) + "\n")
print(json.dumps(res, indent=1))
