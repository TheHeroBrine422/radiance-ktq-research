#!/usr/bin/env python3
"""w296 psum.py [GLOB] [--top N] [--md OUT] -- the ranked step tables out of profwin.py's res/TAG.prof.json (data/res/, rank 0): per profile
row (p-BUILD-FILE-tpN-dfX) and unit window (prefill pf = a 2k prompt's 2048-row chunks; decode b1 / batch b4, ctx 0), every op kind and every
ktqi_dense / ktqi_actq geometry ranked by ms a step, its share of the profiled step (ops + the lane's idle `wait`), us a call, and for
ktqi_dense the achieved weight bandwidth (N x K x rate / 8 a call over its time; rate = the file's trunk mean from the load note, the head's
own rate; TP2 rows are a rank's slice as profiled) against the R9700's 644.6 GB/s. radiance's per-op profiler adds a sync a op: small ops read
long, so shares are of the profiled step, not of the unprofiled one."""
import glob, json, os, re, sys
ROOF = 644.6
TOPS = 383.0   # int8 dense WMMA, nominal clocks (the 210 W cap runs lower)
HEAD = {"q2": 2.375, "q25": 2.5, "q4": 3.75}   # output.weight's rate (rad-info -v)
TRUNK = {"q2": 1.987, "q25": None, "q4": 4.032}   # trunk mean (load note); q25 read from the serve log when present
av = sys.argv[1:]; top = 18; md = None
if "--top" in av: i = av.index("--top"); top = int(av[i + 1]); del av[i:i + 2]
if "--md" in av: i = av.index("--md"); md = av[i + 1]; del av[i:i + 2]
G = av[0] if av else "p-*"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "res")
out = []
def say(s=""): out.append(s); print(s)
for f in sorted(glob.glob(os.path.join(D, G + ".prof.json"))):
    tag = os.path.basename(f)[:-10]
    m = re.match(r"p-(\w+?)-(q\w+)-tp(\d)-(dfon|dfoff|pf8)", tag)
    if not m: continue
    b, q, tp, df = m.groups(); tp = int(tp)
    rate = TRUNK.get(q)
    sl = os.path.join(D, tag + ".serve.log")
    if os.path.exists(sl):
        for l in open(sl, errors="replace"):
            mm = re.search(r"kernel options: ([\d.]+) bpw", l)
            if mm: rate = float(mm.group(1)); break
    P = json.load(open(f)); every = P["every"]; seen = set()
    for u in P["units"]:
        for wn, w in u["win"].get("0", {}).items():
            key = (u["kind"], u["batch"], wn)
            if key in seen: continue   # the unit's second run: the same table again
            seen.add(key)
            n = (w["tables"][1] - w["tables"][0]) * every
            tot = sum(v[1] for v in w["kind"].values()); wait = sum(v[2] for v in w["kind"].values())
            step = (tot + wait) / n
            if wn == "pf" and (u.get("prompt_tokens") or 0) < 4096: continue   # a 2k prompt's window mixes in decode steps
            unit = f"prefill {u['prompt_tokens']} (2048-row chunks)" if wn == "pf" else f"{u['kind']} b{u['batch']}"
            say(f"\n### {tag} | {unit} | profiled {step:.2f} ms a step ({tot / n:.2f} in ops + {wait / n:.2f} idle wait), server step in this profiled run "
                f"{u['step_ms'] or 0:.2f} ms, {u['tok_step'] or 0:.2f} tok a step, rate {rate} bpw\n")
            say("| op (geometry) | calls a step | ms a step | share | us a call | GB/s (weights) / TOPS | of roofline |")
            say("|---|---|---|---|---|---|---|")
            rows = []
            for k, v in w["kind"].items():
                if k in ("ktqi_dense", "ktqi_actq"): continue
                rows.append((v[1] / n, k, v[0] / n, v[1] / v[0] * 1e3 if v[0] else 0, None))
            for g, v in w["shape"].items():
                c, ms = v
                mm = re.search(r"N=(\d+) K=(\d+)", g); bw = None
                if g.startswith("ktqi_dense") and mm:
                    N, K = int(mm[1]), int(mm[2]); r = HEAD.get(q) if N == 248320 else rate
                    if wn == "pf": bw = -2 * N * K * 2048 / (ms / c * 1e-3) / 1e12   # negative: TOPS (2048-row chunk), not GB/s
                    elif r: bw = N * K * r / 8 / (ms / c * 1e-3) / 1e9
                lab = re.sub(r" codebook=mad| eps=1e-06| wadd=1| int8_verify=\d", "", g)
                rows.append((ms / n, lab, c / n, ms / c * 1e3, bw))
            rows.sort(key=lambda x: -x[0])
            for msps, lab, cps, usc, bw in rows[:top]:
                if bw is not None and bw < 0:   # prefill: int8 TOPS against the R9700's 383 (dense WMMA, nominal clocks)
                    cell, of = f"{-bw:.0f} TOPS", f"{-100 * bw / TOPS:.0f} %"
                else:
                    cell, of = ("", "") if bw is None else (f"{bw:.0f}", f"{100 * bw / ROOF:.0f} %")
                say(f"| {lab} | {cps:.1f} | {msps:.3f} | {100 * msps / step:.1f} % | {usc:.1f} | {cell} | {of} |")
            say(f"| (idle wait before launches) | | {wait / n:.3f} | {100 * wait / n / step:.1f} % | | | |")
def cls(op, geo):
    if op == "ktqi_dense": return "head" if "N=248320" in geo else "trunk GEMM / GEMV (ktqi_dense)"
    if op == "ktqi_actq": return "norm + quant sites (ktqi_actq)"
    if op in ("all_reduce", "ar_rmsnorm"): return "all-reduce (+ norm)"
    if op.startswith("gdn_"): return "delta net (gdn_*)"
    if op in ("attn_paged", "qk_norm_rope_gate_kv_store", "kv_store", "rope", "rope_table"): return "attention"
    if op in ("gemm_nt_q", "gemm_nt", "quant_act_fp8", "quant_act_i8", "ktqi_rerank", "row_topk", "cast", "add") or op.startswith("dflash"): return "DFlash2 drafter + rerank"
    return "norms / elementwise / other"
CL = ["trunk GEMM / GEMV (ktqi_dense)", "head", "norm + quant sites (ktqi_actq)", "all-reduce (+ norm)", "delta net (gdn_*)", "attention",
      "DFlash2 drafter + rerank", "norms / elementwise / other", "idle wait"]
if "--classes" in sys.argv or md:
    say("\n### Share of the profiled step by class (rank 0)\n")
    say("| row | unit | profiled ms a step | " + " | ".join(CL) + " |")
    say("|---" * (3 + len(CL)) + "|")
    for f in sorted(glob.glob(os.path.join(D, G + ".prof.json"))):
        tag = os.path.basename(f)[:-10]; P = json.load(open(f)); seen = set()
        for u in P["units"]:
            for wn, w in u["win"].get("0", {}).items():
                key = (u["kind"], u["batch"], wn)
                if key in seen or (wn == "pf" and (u.get("prompt_tokens") or 0) < 4096): continue
                seen.add(key)
                acc = dict.fromkeys(CL, 0.0)
                for k, v in w["kind"].items():
                    if k in ("ktqi_dense",): continue
                    acc[cls(k, "")] += v[1]
                for g, v in w["shape"].items():
                    if g.startswith("ktqi_dense"): acc[cls("ktqi_dense", g)] += v[1]
                acc["idle wait"] = sum(v[2] for v in w["kind"].values())
                tot = sum(acc.values()); n = (w["tables"][1] - w["tables"][0]) * P["every"]
                unit = "prefill 8k" if wn == "pf" else f"{u['kind']} b{u['batch']}"
                say(f"| {tag} | {unit} | {tot / n:.2f} | " + " | ".join(f"{100 * acc[c] / tot:.1f}" for c in CL) + " |")
if md: open(md, "w").write("\n".join(out) + "\n")
