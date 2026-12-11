#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkplan345.py (w345: = w344's mkplan344.py + --heal-deep) OUTDIR [--rounds 8] [--round-rows 2500000] [--heal-rows 5000000] [--V 12] [--Q 1024] [--mt DIR] [--no-retired-judges] (box2, CPU) -- w344: the training data plan of the big long-context FTR run.
Inputs (box2): the V1.1 finals' inventory (w236 / w246: ids-xgap.json, ids-tset1.json, calib-exclude.json, calib-deep.json, xg-deep.json; spec246.json = the template), calib-ids344.json (pools-v3 qad + fit + search minus
the 856 verify docs; `keep_incl_retired` = the V1.1 finals' view: jc228 / j217 / jlong are retired judges and were trained in the finals; --no-retired-judges drops them), the multi-turn stratum golden (--mt, w344's mt344).
What it does:
  1. monitor set: 64 calib qad-pool docs (10 multi-turn chats with >= 3 assistant turns, 6 other wildchat, the rest stratified by source; <= 16k tokens), never trained (fixed-eval monitor of every round; E0).
  2. per source (calib, xgap, tset1 [by session], tset2, mt344) the documents in a hash order (sha256 of source|id); every round and the heal take the next block of ROWS = share x budget (cyclic: a source that runs out starts a second epoch,
     counted and reported). Shares (of gen rows, deep traces on top): calib .38, xgap .335, tset2 .14, tset1 .035, mt344 .10 (V1.1: calib .40, xgap .35, tset2 .147, tset1 .037, each x .95 + the new stratum); the heal's last 16 % is calib-heavy as the finals.
  3. documents longer than the round can host are NOT truncated: a round of S steps (rows / (0.55 V Q), the finals' occupancy) hosts a document of up to (S - 6) x Q tokens, so a source's block drops (and reports) documents above that.
  4. deep traces (the finals' 8: 6 calib ~245k tokens, 2 xg ~128k): one a round (starting at step 0; 8 rounds = the 8 traces once); the heal re-reads two calib traces.
  5. one plan231 spec per round + heal (plan246.py format) and a dry run of plan246.py (CPU) -> OUTDIR/plans/<name>.json + summaries (shares, steps, deep starts, cost balance).
Public: only counts. The plans list document ids (user traces among them): they stay on box2."""
import argparse, collections, hashlib, json, math, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--round-rows", type=float, default=2_500_000); ap.add_argument("--heal-rows", type=float, default=5_000_000)
ap.add_argument("--V", type=int, default=12); ap.add_argument("--Q", type=int, default=1024); ap.add_argument("--mt", default="/data/q27/pools344/mt/golden"); ap.add_argument("--no-retired-judges", action="store_true")
ap.add_argument("--heal-deep", default="calib45", choices=("calib45", "xg1", "none"), help="w345: the heal's deep traces: calib45 = w344's two calib ~245k traces (deep_calib[4:6]); xg1 = the second xg ~128k trace; none")
ap.add_argument("--no-run", action="store_true"); ap.add_argument("--dedup", default=""); ap.add_argument("--dedup-th", type=float, default=0.5); ap.add_argument("--ranks", type=int, default=2)
a = ap.parse_args(); O = a.out; os.makedirs(f"{O}/ids", exist_ok=True); os.makedirs(f"{O}/plans", exist_ok=True)
Q_ = "/data/q27"; INV = f"{Q_}/w236/inv"; BASE = json.load(open(f"{Q_}/w246/inv/spec246.json"))
SHARE = {"calib": 0.38, "xgap": 0.335, "tset2": 0.14, "tset1": 0.035, "mt344": 0.10}      # sums to .99; the deep trace (one a round, ~0.1-0.25 M rows) tops the round up
CAL = f"{Q_}/challenge/golden/calib"


def jl(p): return json.load(open(p))


def gold(dir_, mask=None):
    k = jl(f"{dir_}/kld.json")["docs"]; m = np.fromfile(mask or f"{dir_}/gen.u8", np.uint8)
    return k, m


def rows_of(k, m, i): d = k[i]; return int(m[d["row0"]:d["row0"] + d["tokens"] - 1].sum())


def h(s): return hashlib.sha256(s.encode()).hexdigest()


ids_c = jl(f"{Q_}/w344/in/calib-ids344.json"); calib_all = ids_c["keep" if a.no_retired_judges else "keep_incl_retired"]
deep_calib = [int(i) for i in jl(f"{INV}/calib-deep.json")]; deep_xg = [int(i) for i in jl(f"{INV}/xg-deep.json")]
kc, mc = gold(CAL); turns = {}
for i, l in enumerate(open(f"{Q_}/challenge/corpus/calib.jsonl")): turns[i] = l.count("<|im_start|>assistant")
srcname = [d["source"] for d in kc]
# 1. monitor docs
pool = json.load(open("/data/q27/w344/in/pools-v3-pool.json")); qad = [i for i in calib_all if pool[i] == "qad" and i not in deep_calib and kc[i]["tokens"] <= 16384 and rows_of(kc, mc, i) >= 200]
lc_train = set(jl(f"{Q_}/w344/in/lc-train-docs.json")) if os.path.exists(f"{Q_}/w344/in/lc-train-docs.json") else set()
cand = sorted((i for i in qad if i not in lc_train), key=lambda i: h(f"344mon|{i}"))
mt_docs = [i for i in cand if turns[i] >= 3][:10]; wc = [i for i in cand if srcname[i] == "wildchat" and i not in mt_docs][:6]; rest = [i for i in cand if i not in mt_docs and i not in wc]
bysrc = collections.defaultdict(list)
for i in rest: bysrc[srcname[i]].append(i)
tot = sum(len(v) for v in bysrc.values()); mon = mt_docs + wc
for s, v in sorted(bysrc.items(), key=lambda kv: -len(kv[1])): mon += v[:max(1, round(48 * len(v) / tot))]
mon = sorted(mon[:64]); json.dump(mon, open(f"{O}/ids/monitor344.json", "w"))
print("monitor docs", len(mon), "multi-turn", sum(turns[i] >= 3 for i in mon), "rows", sum(rows_of(kc, mc, i) for i in mon), dict(collections.Counter(srcname[i] for i in mon)))
excl_cal = set(mon) | set(deep_calib) | {int(x) for x in jl(f"{INV}/calib-exclude.json")}
calib = [i for i in calib_all if i not in excl_cal]
# 2. sources: unit = ([doc ids], gen rows, longest document tokens); rows / tokens by data181.Gold, the plan builder's own measure (branch sources: the scored cut only)
sys.path.insert(0, f"{Q_}/w246/code/v3/qad181")
import data181 as D
GOLD = {"calib": ("calib", CAL, None), "xgap": ("xg-fin", f"{Q_}/queue/ext/gold/xg-fin", f"{Q_}/queue/ext/genmask/xg-fin.u8"), "tset2": ("tset2", f"{Q_}/queue/ext/gold/tset2", f"{Q_}/queue/ext/genmask/tset2.u8"),
        "tset1": ("tset1", f"{Q_}/queue/ext/gold/tset1", f"{Q_}/queue/ext/genmask/tset1.u8"), "mt344": ("mt344", a.mt, None)}
G_ = {s: D.Gold(d, g, genfile=mk) for s, (g, d, mk) in GOLD.items() if s != "mt344" or os.path.exists(f"{a.mt}/kld.json")}
def unit(s, i): g = G_[s]; return ([i], g.nrows(i, g.ntok(i)), g.ntok(i))
EX = collections.defaultdict(set)                    # dedup344.py: documents whose scored 13-gram windows are >= --dedup-th in ONE judge group (F / F2 / LC / LD / public / verify) are not trained
if a.dedup:
    for fn in a.dedup.split(","):
        J = jl(fn)
        for nm, c in J["candidates"].items(): EX[nm] = {x["doc"] for x in c["rows"] if max(x[g] / max(x["windows_scored"], 1) for g in J["groups"]) >= a.dedup_th}
    print("dedup exclusions", {k: len(v) for k, v in EX.items()}, "at", a.dedup_th)
SRC = {"calib": [unit("calib", i) for i in calib if i not in EX["calib"]]}
xg_ids = [int(i) for i in jl(f"{INV}/ids-xgap.json") if int(i) not in deep_xg and int(i) not in EX["xgap"]]
SRC["xgap"] = [unit("xgap", i) for i in xg_ids]
SRC["tset2"] = [unit("tset2", i) for i in range(len(G_["tset2"].docs)) if i not in EX["tset2"]]
meta1 = [json.loads(l) for l in open(f"{Q_}/queue/ext/gold/tset1/corpus.meta.jsonl")]; ses = collections.defaultdict(list)
for i in (int(x) for x in jl(f"{INV}/ids-tset1.json")):
    if i not in EX["tset1"]: ses[meta1[i]["sidx"]].append(i)
SRC["tset1"] = [(v, sum(unit("tset1", i)[1] for i in v), max(unit("tset1", i)[2] for i in v)) for v in ses.values()]
mt_ok = "mt344" in G_
if mt_ok: SRC["mt344"] = [unit("mt344", i) for i in range(len(G_["mt344"].docs)) if i not in EX["mt344"]]
else:
    print("mt344 golden missing: planned without the multi-turn stratum (shares renormalised)"); SHARE.pop("mt344")
    t = sum(SHARE.values()); SHARE = {k: v / t for k, v in SHARE.items()}
order = {s: sorted(u, key=lambda x: h(f"344|{s}|{x[0][0]}")) for s, u in SRC.items()}
print({s: (len(u), sum(x[1] for x in u)) for s, u in SRC.items()})
ptr = {s: [0, 0] for s in SRC}                                    # [position, epochs completed]
report = {"sources": {s: {"units": len(u), "gen_rows": sum(x[1] for x in u)} for s, u in SRC.items()}, "monitor": {"docs": len(mon)}, "plans": {}}


def take(s, rows, max_tok):
    out = []; got = 0; dropped = 0; n = len(order[s])
    while got < rows:
        u = order[s][ptr[s][0]]; ptr[s][0] += 1
        if ptr[s][0] >= n: ptr[s][0] = 0; ptr[s][1] += 1
        if u[2] > max_tok: dropped += 1; continue
        out.append(u); got += u[1]
        if ptr[s][1] >= 3: raise SystemExit(f"{s}: more than 3 epochs")
    return out, got, dropped


def make(name, budget, deep_cal, deep_x, heal=False):
    steps = int(budget // (0.55 * a.V * a.Q)); max_tok = (steps - 6) * a.Q;       # ~0.55 gen rows per slot (V1.1: 14.8M rows in 1,174 steps of 24 x 1,024; here 3.1M in ~520 at V 12)
    spec = json.loads(json.dumps(BASE))
    spec.update({"V": a.V, "Q": a.Q, "ranks": a.ranks, "budget_rows": float(budget), "seed": 344, "max_deep_per_rank": 1}); spec.pop("fixed_eval", None); spec.pop("phases_rows", None)
    spec["exclude_calib"] = [f"{O}/ids/verify344.json", f"{O}/ids/monitor344.json", f"{INV}/calib-exclude.json"]; spec["share_windows"] = []
    if heal: spec["share_windows"] = [[0.84 * budget, {"calib": 0.7, "mt344": 0.1, "xgap": 0.1, "tset2": 0.1} if mt_ok else {"calib": 0.8, "xgap": 0.1, "tset2": 0.1}]]
    spec["sources"] = {}; info = {"steps": steps, "max_doc_tokens": max_tok, "sources": {}}; chosen = {}
    for s, sh in SHARE.items():
        us, got, dr = take(s, sh * budget * 1.02, max_tok); ids = sorted(i for u in us for i in u[0]); chosen[s] = ids
        json.dump(ids, open(f"{O}/ids/{name}-{s}.json", "w")); g, d, mk = GOLD[s]
        sp = {"golden": g, "dir": d, "ids": f"{O}/ids/{name}-{s}.json", "share": sh}
        if mk: sp["genmask"] = mk
        if s == "calib": sp["cap"] = 131072
        if s == "xgap": sp["cap"] = 131072
        if s == "tset1": sp["branch"] = True; sp["session_key"] = "sidx"
        spec["sources"][s] = sp; info["sources"][s] = {"units": len(us), "gen_rows": got, "dropped_too_long": dr, "epoch_after": ptr[s][1]}
    ds = []; ntr = sum(1 for i in deep_x if G_["xgap"].ntok(i) <= max_tok) + sum(1 for i in deep_cal if G_["calib"].ntok(i) <= max_tok)       # plan246: `starts` is ONE list over all deep traces (source order)
    for kind, gname, lst, dirs in (("xgdeep", "xg-fin", deep_x, GOLD["xgap"]), ("calibdeep", "calib", deep_cal, GOLD["calib"])):
        G = G_["xgap" if kind == "xgdeep" else "calib"]; lst = [i for i in lst if G.ntok(i) <= max_tok]
        if not lst: continue
        sp = {"golden": gname, "dir": dirs[1], "deep": True, "ids": f"{O}/ids/{name}-{kind}.json", "starts": [0] * ntr}
        if dirs[2]: sp["genmask"] = dirs[2]
        json.dump(lst, open(sp["ids"], "w")); spec["sources"][kind] = sp; ds += lst
    info["deep_traces"] = {"xg": [i for i in deep_x if G_["xgap"].ntok(i) <= max_tok], "calib": [i for i in deep_cal if G_["calib"].ntok(i) <= max_tok], "excluded_too_long": [i for i in deep_cal if G_["calib"].ntok(i) > max_tok]}
    json.dump(spec, open(f"{O}/plans/spec-{name}.json", "w"), indent=1); report["plans"][name] = info
    # the same slice as an ORDERED item list for a one-stream trainer (V 1, Q 16,384: qad343-style; documents whole, no deep-trace scheduling): hash order, the deep traces at the middle of the round.
    # tset1 cuts are `branch` items (a plain trainer re-reads each session prefix: drop them there, their share goes to xgap)
    its = []
    for s_, ids in chosen.items():
        g, d, mk = GOLD[s_]
        for i in ids: its.append({"s": s_, "g": g, "dir": d, "mask": mk, "doc": int(i), "tokens": int(G_[s_].ntok(i)), "rows": int(G_[s_].nrows(i, G_[s_].ntok(i))), "branch": s_ == "tset1"})
    its.sort(key=lambda x: h(f"344-order|{name}|{x['s']}|{x['doc']}"))
    dp = [{"s": "deep", "g": ("xg-fin" if k == "xgdeep" else "calib"), "dir": GOLD["xgap" if k == "xgdeep" else "calib"][1], "mask": GOLD["xgap" if k == "xgdeep" else "calib"][2], "doc": int(i),
           "tokens": int(G_["xgap" if k == "xgdeep" else "calib"].ntok(i)), "rows": int(G_["xgap" if k == "xgdeep" else "calib"].nrows(i, G_["xgap" if k == "xgdeep" else "calib"].ntok(i))), "branch": False}
          for k in ("xgdeep", "calibdeep") for i in (spec["sources"].get(k, {}).get("ids") and jl(spec["sources"][k]["ids"]) or [])]
    for j, x in enumerate(dp): its.insert(len(its) // 2 + j, x)
    json.dump({"round": name, "rows": sum(x["rows"] for x in its), "docs": len(its), "items": its}, open(f"{O}/plans/items-{name}.json", "w"))
    if not a.no_run:
        env = dict(os.environ, PYTHONPATH=f"{Q_}/w246/code/v3/qad181")
        r = subprocess.run([sys.executable, f"{Q_}/w246/code/v3/qad246/plan246.py", f"{O}/plans/spec-{name}.json", f"{O}/plans/plan-{name}.json", "--steps-tsv", f"{O}/plans/steps-{name}.tsv"], capture_output=True, text=True, env=env)
        open(f"{O}/plans/plan-{name}.log", "w").write(r.stdout + r.stderr); info["builder_rc"] = r.returncode
        if r.returncode == 0:
            p = jl(f"{O}/plans/plan-{name}.json")["summary"]; info["summary"] = {k: p[k] for k in ("steps", "last", "rows_to_last", "share_rows", "step_cost_per_rank", "carried_gib_per_rank", "forced_over_bound", "source_exhausted_at_step", "trace_ends_by_last", "planned_starts") if k in p}
        else: info["builder_tail"] = (r.stdout + r.stderr)[-600:]
    print(name, json.dumps({k: v for k, v in info.items() if k != "summary"}), flush=True)


json.dump(sorted(ids_c["verify"]), open(f"{O}/ids/verify344.json", "w"))
TR = [(deep_xg[0:1], []), ([], deep_calib[0:1]), (deep_xg[1:2], []), ([], deep_calib[1:2]), ([], deep_calib[2:3]), ([], deep_calib[3:4]), ([], deep_calib[4:5]), ([], deep_calib[5:6])]      # one deep trace a round (8 traces, 8 rounds)
for r in range(a.rounds):
    dx, dc = TR[r % len(TR)]
    make(f"r{r + 1:02d}", a.round_rows, dc, dx)
make("heal", a.heal_rows, {"calib45": deep_calib[4:6], "xg1": [], "none": []}[a.heal_deep], {"calib45": [], "xg1": deep_xg[1:2], "none": []}[a.heal_deep], heal=True)
json.dump(report, open(f"{O}/report344.json", "w"), indent=1)
