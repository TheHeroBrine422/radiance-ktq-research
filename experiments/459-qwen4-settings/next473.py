#!/usr/bin/env python3
"""next473.py K gate15|best -- RULES.md's conditional arms from reads/pooled.json: `gate15` prints on-1.5-0_0_0 when gate 1.0 is below 0.5; `best` prints the best-set arm (empty line: nothing beats the reference by more than the jitter floor)."""
import json, sys
K, what = sys.argv[1:3]; P = json.load(open("/hero/q27/w473/reads/pooled.json"))[K]; r = P["on-0-0_0_0"]; J = max(abs(P[f"on-0-0_0_0-j{i}"] - r) for i in (1, 2))
if what == "gate15": print("on-1.5-0_0_0" if P["on-1.0-0_0_0"] < P["on-0.5-0_0_0"] else ""); sys.exit()


def pick(c, zero="0"): b = min(c, key=c.get); return b if c[b] < r - J else zero


g = pick({s: P[f"on-{s}-0_0_0"] for s in ("0.5", "1.0", "1.5") if f"on-{s}-0_0_0" in P}); al = [pick({a: P["on-0-" + "_".join(a if i == j else "0" for j in range(3))] for a in opts}) for i, opts in enumerate((("-1", "1"), ("1", "1.5", "3"), ("-1", "1")))]
rf = "off" if P["off-0-0_0_0"] < P["on-0-0_0_0"] else "on"; arm = f"{rf}-{g}-{'_'.join(al)}"; print("" if arm in P else arm); print(f"K{K}: jitter floor {100 * J / r:.2f} %, best set {arm}", file=sys.stderr)
