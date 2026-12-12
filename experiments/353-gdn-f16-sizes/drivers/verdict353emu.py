#!/usr/bin/env python3
"""verdict353emu.py (box2, @cpu queue line; numpy only) -- PREREG353 item 2 verdicts: per-token f16 state rounding (rnd-f16-4.00) vs its unrounded control (ctl-f32-4.00), trainer read path, half A of F-CX / F-XC / LC.
Output check: both eval-<set>.json exist, per-document sums finite and positive, doc counts 150 / 152 / 20, the two arms differ. Rule: F-CX A / F-XC A pass = HL <= 1.005; LC-A pass = HL <= 1.05; inconclusive = above but CI contains the threshold;
negative (real, small) = CI lower bound above it. Writes /data/q27/w353/verdict-emu-4.00.txt and appends the lines to /data/q27/w353/verdicts.log."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/lib"); import perdoc346 as P
R = "/data/q27/w353/reads-py"; lines = []; ok = True
for pool, thr, n_exp in (("cxA", 1.005, 150), ("xcA", 1.005, 152), ("lcA", 1.05, 20)):
    fa, fb = f"{R}/ctl-f32-4.00/eval-{pool}.json", f"{R}/rnd-f16-4.00/eval-{pool}.json"
    if not (os.path.exists(fa) and os.path.exists(fb)): lines.append(f"VERDICT {time.strftime('%F %T')} V1 4.00 per-token f16 {pool}: NOT AVAILABLE (eval missing); OUTPUT CHECK FAILED"); ok = False; continue
    a, b = json.load(open(fa))["docs"], json.load(open(fb))["docs"]; good = len(a) == len(b) == n_exp and all(np.isfinite(d["kl_sum"]) and d["kl_sum"] > 0 for d in a + b) and any(x["kl_sum"] != y["kl_sum"] for x, y in zip(a, b))
    c = P.cmp(a, b, f"V1 4.00 {pool} per-token f16 / ctl"); lo, hi = c["hl_ci90"]; ok &= bool(good)
    v = "PASS" if c["hl"] <= thr else ("NEGATIVE-small (real)" if lo > thr else "INCONCLUSIVE")
    lines.append(f"VERDICT {time.strftime('%F %T')} V1 4.00 per-token f16 / unrounded, {pool} (rule HL <= {thr}): {v}; HL {c['hl']:.4f} [{lo:.4f}, {hi:.4f}], ratio of means {c['ratio_of_means']:.4f}, KL {c['base_mean_kl']:.5f} -> {c['arm_mean_kl']:.5f} "
                 f"(abs {c['abs_change_per_row']:+.2e}/row), docs better/worse/>=1.5x {c['docs_better']}/{c['docs_worse']}/{c['docs_ge_1p5x']}, tail-rule docs {c['tail_rule_fires']}" + ("" if good else "; OUTPUT CHECK FAILED"))
    lines.append(json.dumps(c))
open("/data/q27/w353/verdict-emu-4.00.txt", "w").write("\n".join(lines) + "\n")
open("/data/q27/w353/verdicts.log", "a").write("\n".join(l for l in lines if l.startswith("VERDICT")) + "\n"); print("\n".join(l for l in lines if l.startswith("VERDICT"))); sys.exit(0 if ok else 1)
