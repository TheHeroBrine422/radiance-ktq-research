#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""plan351.py {shipped|v11} (w351, box2 CPU) -- the grid's batch axis from w350's B_noise (RULES.md stage 3) -> /data/q27/w351/plan.json + an events line.
Two queue lines call it: `shipped` once the shipped json exists, `v11` once the three K = 1 cells have ended (and the V1.1 json exists). The first one to run
decides; the other finds plan.json and does nothing. `shipped` refuses (rc 0, no plan) if a plan exists already. Also usable as a pure function (decide()) by
the tests."""
import json, math, os, subprocess, sys

W = "/data/q27/w351"; SRC = {"shipped": ("/data/q27/w350/ana/bnoise-shipped-v11.json", "shipped"), "v11": ("/data/q27/w350/ana/bnoise-v11.json", "v11")}
RW8B = "/data/q27/w349/runs/Rwide8b/ckpt-2e+06/.done"


def decide(B, lo, u, kmax):
    """(K list, note) per RULES.md: B / its CI lower bound lo in positions, u = rows per 12k step, kmax = the memory cap on K"""
    if not (B is not None and math.isfinite(B) and B > 0) or not (lo is not None and math.isfinite(lo)) or lo < 2 * u:
        return [1, 2, 4], f"B not finite or its CI lower bound < 2u ({lo} < {2 * u:.0f}) -> fallback {{1, 2, 4}}"
    Kb = round(B / u); Kq = max(2, round(B / (4 * u)))
    if Kb > kmax: return [1, kmax // 2, kmax], f"B = {Kb} windows > K_max {kmax}: the grid cannot reach B on a pair; largest tested = K_max {kmax}"
    if 1 < Kq < Kb: return [1, Kq, Kb], f"K = {{1, round(B/4u) = {Kq}, round(B/u) = {Kb}}}"
    return [1, 2, 4], f"rounding collides (Kq {Kq}, Kb {Kb}) -> {{1, 2, 4}}"


def main():
    which = sys.argv[1]; out = f"{W}/plan.json"
    if os.path.exists(out): print("plan exists:", open(out).read()); return 0
    path, key = SRC[which]
    R = json.load(open(path))[key]; S = R["short"]
    B, lo, hi, u = S["B_pos"], S["ci90"]["B_pos"][0], S["ci90"]["B_pos"][1], R["our_batch_positions"]
    kmax = 8 if os.path.exists(RW8B) else 4
    K, note = decide(B, lo, u, kmax)
    lrs = {f"B{i + 1}": [2.5e-5 * math.sqrt(k) * m for m in (0.5, 1, 2)] for i, k in enumerate(K)}
    z = {"source": which, "file": path, "B_short": B, "B_short_ci90": [lo, hi], "B_all": R["all"]["B_pos"], "B_all_ci90": R["all"]["ci90"]["B_pos"],
         "u_rows_per_12k_step": u, "K_max": kmax, "Rwide8b_trained": os.path.exists(RW8B), "K": K, "note": note, "lr": lrs}
    json.dump(z, open(out + ".part", "w"), indent=1); os.replace(out + ".part", out)
    ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
    open(f"{W}/events.log", "a").write(f"{ts} PLAN (B_noise from {which}): B {B:.0f} [{lo:.0f}, {hi:.0f}] positions (short), u {u:.0f}, K_max {kmax} -> K {K} "
                                       f"(batches {', '.join(f'{k * 12288}' for k in K)} positions); {note}\n")
    print(json.dumps(z, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
