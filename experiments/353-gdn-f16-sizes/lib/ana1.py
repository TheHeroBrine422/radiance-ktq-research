#!/usr/bin/env python3
"""ana1.py (w353 item 1; VM) -- paired f16 / f32 comparisons of the native radiance reads (data/w353/reads/perdoc-*.json; LD-A bands from /tmp/w353rows). Prints markdown rows + writes data/w353/item1-summary.json."""
import json, os, subprocess, sys
R = "/workspace/forks/radiance-ktq-research-w353"; sys.path.insert(0, f"{R}/experiments/353-gdn-f16-sizes/lib")
import perdoc346 as P
out = []
for fam, sz in (("v1", "5.00"), ("v1", "4.00")):
    for pool, chunk in (("ldA", 2048), ("lcA", 2048), ("lcA", 64), ("cxA", 64)):
        a, b = f"{R}/data/w353/reads/perdoc-{fam}-{sz}-{pool}-f32-c{chunk}.json", f"{R}/data/w353/reads/perdoc-{fam}-{sz}-{pool}-f16-c{chunk}.json"
        if not (os.path.exists(a) and os.path.exists(b)): continue
        c = P.cmp(json.load(open(a))["docs"], json.load(open(b))["docs"], f"{fam} {sz} {pool} c{chunk}"); c.update(size=sz, pool=pool, chunk=chunk); out.append(c)
        print(f"| {sz} | {pool} | {chunk} | {c['docs']} | {c['rows']:,} | {c['base_mean_kl']:.6f} -> {c['arm_mean_kl']:.6f} | {c['hl']:.4f} [{c['hl_ci90'][0]:.4f}, {c['hl_ci90'][1]:.4f}] | {c['ratio_of_means']:.4f} | {c['abs_change_per_row']:+.2e} | {c['docs_better']} / {c['docs_worse']} / {c['docs_ge_1p5x']} | {c['tail_rule_fires']} |")
json.dump(out, open(f"{R}/data/w353/item1-summary.json", "w"), indent=1)
for sz in ("4.00", "5.00"):
    fa, fb = f"/tmp/w353rows/v1-{sz}-ldA-f32-c2048.rows", f"/tmp/w353rows/v1-{sz}-ldA-f16-c2048.rows"
    if os.path.exists(fa) and os.path.exists(fb):
        print(subprocess.run([sys.executable, "-I", f"{R}/experiments/353-gdn-f16-sizes/lib/bands346.py", f"{R}/data/w353/golden/ldA", fa, fb, f"ldA-{sz}"], capture_output=True, text=True).stdout)
