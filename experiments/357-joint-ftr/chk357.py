#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""chk357.py [--compare-only] (w357, INDEX #345; box2, one card pair through pair343.sh) -- the trainer checks before anything else (RULES.md §0), one pair, in order:
CHK-REF, CHK-REF2 (the reference twice: warm Triton cache), CHK-NEW, CHK-RES (to step 2, then resumed), CHK-WO, CHK-DEPTH (each `run357.py train NAME`), then:
  (a) per step train KL of CHK-NEW vs CHK-REF2 (and REF vs REF2 = the run-to-run floor); the scales after step 4 (state.pt) NEW vs REF2: max |diff|;
      the scales' lr per step (NEW lr357.jsonl vs REF train.jsonl lr).
      PASS iff every step's train KL agrees within max(1e-5 relative, 2 x the REF / REF2 difference) and the lr per step is equal (rel 1e-9).
  (b) CHK-NEW's run.log "trainable:" line == 718 vectors (714 scale vectors + 4 freed tensors).
  (c) peak card memory (train.jsonl peak_gib / peak_gib_b) of NEW, WO, DEPTH; PASS iff all three ran their steps (no OOM).
  (d) resume (lead 12-12, plan231 + streams): CHK-RES = CHK-NEW's spec stopped at step 2 and resumed to 4; PASS iff steps 1-2 match CHK-NEW within 1e-5 and
      steps 3-4 within 1e-3 relative (rounding-level: the open streams' states are rebuilt from their prefixes on a resume; branch snapshots by plancheck357).
-> /data/q27/w357/chk/CHK.json, one events.log line, /data/q27/w357/chk/CHK_OK only when all pass (the queue's gate for everything after)."""
import json, os, re, subprocess, sys
import torch

W = "/data/q27/w357"; PY = "/data/q27/venv/bin/python"; RUN = f"{W}/code/experiments/357-joint-ftr/run357.py"
NAMES = [["CHK-REF"], ["CHK-REF2"], ["CHK-NEW"], ["CHK-RES", "--stop-at", "2"], ["CHK-RES"], ["CHK-WO"], ["CHK-DEPTH"]]
RES_TOL = 1e-3                    # the resume check: rounding-level tier (a resumed run rebuilds the open streams' states from their prefixes)


def jl(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def main_steps(n): return {r["step"]: r for r in jl(f"{W}/runs/{n}/train.jsonl") if r.get("what") == "main"}


def trainable(n):
    p = f"{W}/runs/{n}/run.log"
    tl = [l for l in open(p) if "trainable:" in l] if os.path.exists(p) else []
    if not tl: return None, None
    m = re.search(r"trainable: (\d+) vectors / (\d+) values \(frozen: (\d+) vectors", tl[-1]); return (int(m.group(1)) if m else None), tl[-1].strip()


def scales(n):
    z = torch.load(f"{W}/runs/{n}/state.pt", weights_only=False, map_location="cpu")["snap"]["cur"]
    return {k: v.float() for k, v in z.items() if k.endswith((":r", ":c"))}


def compare():
    out = {"a": {}, "b": {}, "c": {}}
    R1, R2, NW = main_steps("CHK-REF"), main_steps("CHK-REF2"), main_steps("CHK-NEW")
    steps = sorted(set(R1) & set(R2) & set(NW))
    rel = lambda x, y: abs(x - y) / max(abs(y), 1e-30)
    rows = [{"step": s, "ref": R1[s]["train_kl"], "ref2": R2[s]["train_kl"], "new": NW[s]["train_kl"], "new_vs_ref2": rel(NW[s]["train_kl"], R2[s]["train_kl"]),
             "ref_vs_ref2": rel(R1[s]["train_kl"], R2[s]["train_kl"]), "lr_ref": R2[s]["lr"]} for s in steps]
    lrs = {r["step"]: r["lr_s"] for r in jl(f"{W}/runs/CHK-NEW/lr357.jsonl")}
    for r in rows: r["lr_s_new"] = lrs.get(r["step"])
    ok_kl = len(steps) >= 4 and all(r["new_vs_ref2"] <= max(1e-5, 2 * r["ref_vs_ref2"]) for r in rows)
    ok_lr = len(steps) >= 4 and all(r["lr_s_new"] is not None and abs(r["lr_s_new"] - r["lr_ref"]) <= 1e-9 * r["lr_ref"] for r in rows)
    sc = {}
    try:
        A, Bz = scales("CHK-REF2"), scales("CHK-NEW"); common = sorted(set(A) & set(Bz))
        d = [float((A[k] - Bz[k]).abs().max()) for k in common]; mv = [float(A[k].abs().max()) for k in common]
        A1 = scales("CHK-REF"); d1 = [float((A[k] - A1[k]).abs().max()) for k in common]
        sc = {"vectors": len(common), "only_ref2": len(set(A) - set(Bz)), "only_new": len(set(Bz) - set(A)), "max_abs_diff_new_ref2": max(d) if d else None,
              "max_abs_diff_ref_ref2": max(d1) if d1 else None, "max_abs_value": max(mv) if mv else None, "bitwise_equal_vectors": sum(1 for x in d if x == 0.0)}
    except Exception as e: sc = {"error": repr(e)}
    out["a"] = {"steps": rows, "kl_pass": ok_kl, "lr_pass": ok_lr, "scales": sc, "pass": bool(ok_kl and ok_lr)}
    nv, line = trainable("CHK-NEW"); nw, lw = trainable("CHK-WO")
    out["b"] = {"new": line, "wo": lw, "expect": 718, "pass": nv == 718}
    mem = {}
    for n, want in (("CHK-NEW", 4), ("CHK-WO", 4), ("CHK-DEPTH", 3)):
        st = main_steps(n)
        mem[n] = {"steps": len(st), "peak_gib_a": max((r.get("peak_gib", 0) for r in st.values()), default=None),
                  "peak_gib_b": max((r.get("peak_gib_b") or 0 for r in st.values()), default=None),
                  "rss_gib": max((r.get("rss_gib") or 0 for r in st.values()), default=None), "wall_s": [r.get("wall") for r in st.values()], "ran": len(st) >= want}
    out["c"] = {"mem": mem, "pass": all(v["ran"] for v in mem.values())}
    RS = main_steps("CHK-RES"); rs = [{"step": k, "res": RS[k]["train_kl"], "new": NW[k]["train_kl"], "rel": rel(RS[k]["train_kl"], NW[k]["train_kl"])}
                                      for k in sorted(set(RS) & set(NW))]
    fl = {r["step"]: r["ref_vs_ref2"] for r in rows}
    ok_res = len(rs) >= 4 and all(r["rel"] <= (max(1e-5, 2 * fl.get(r["step"], 0.0)) if r["step"] <= 2 else RES_TOL) for r in rs)
    out["d"] = {"steps": rs, "tol_after_resume": RES_TOL, "pass": ok_res}
    out["pass"] = out["a"]["pass"] and out["b"]["pass"] and out["c"]["pass"] and out["d"]["pass"]
    os.makedirs(f"{W}/chk", exist_ok=True); json.dump(out, open(f"{W}/chk/CHK.json", "w"), indent=1)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    worst = max((r["new_vs_ref2"] for r in rows), default=float("nan")); floor = max((r["ref_vs_ref2"] for r in rows), default=float("nan"))
    msg = (f"CHECKS {'PASS' if out['pass'] else 'FAIL'}: (a) {'pass' if out['a']['pass'] else 'FAIL'} train KL NEW vs REF2 max rel {worst:.2e} (REF vs REF2 {floor:.2e}), "
           f"lr {'equal' if ok_lr else 'DIFFERS'}, scales max |diff| {sc.get('max_abs_diff_new_ref2')}; (b) {line}; "
           f"(d) resume {'pass' if ok_res else 'FAIL'} (steps 3-4 rel {max((r['rel'] for r in rs if r['step'] > 2), default=float('nan')):.2e}); (c) peak GiB A/B " +
           ", ".join(f"{n[4:]} {v['peak_gib_a']}/{v['peak_gib_b']}" for n, v in mem.items()))
    with open(f"{W}/events.log", "a") as f: f.write(f"{ts} {msg}\n")
    print(msg)
    if out["pass"]: open(f"{W}/chk/CHK_OK", "w").write(msg + "\n")
    return 0


if __name__ == "__main__":
    if "--compare-only" not in sys.argv:
        for n in NAMES:
            rc = subprocess.run([PY, RUN, "train"] + n).returncode
            print(n, "rc", rc, flush=True)
    try: sys.exit(compare())
    except Exception as e:                                   # no CHK_OK: the chain stays stopped; say so in events.log
        ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
        with open(f"{W}/events.log", "a") as f: f.write(f"{ts} CHECKS ERROR (comparison crashed: {e!r}): no CHK_OK, the W357 chain stays stopped\n")
        raise
