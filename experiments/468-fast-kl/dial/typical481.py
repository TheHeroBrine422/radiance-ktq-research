#!/usr/bin/env python3
"""typical481.py W480_READS DATA468 (VM): the first loop's judge table on the typical document (typical.py of research main), slice J, two draws, old mask; D1 has one draw.  Cell: HL % [95 %] / pooled % / excess mass %."""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval")
from typical import stat  # noqa: E402
W, Q = sys.argv[1:3]; m = json.load(open(f"{Q}/J-docs.json"))["docs"]; r = lambda p: np.array([d["kl_sum"] for d in sorted(json.load(open(p))["docs"], key=lambda d: d["i"])]); L = f"{Q}/loop2b/reads"
X = {"U": [r(f"{W}/U-2.5.json"), r(f"{W}/U-2.5-s1.json")], "loop": [r(f"{L}/LF-a.json"), r(f"{L}/LF-b.json")], "DM": [r(f"{Q}/dial-reads/DM-2.5.json"), r(f"{L}/DM-b.json")], "DT": [r(f"{Q}/dial-reads/DT-2.5.json"), r(f"{L}/DT-b.json")], "price": [r(f"{W}/M2-2.5.json"), r(f"{W}/M2-2.5-s1.json")], "D1": [r(f"{W}/D1-2.5.json")]}
c, s = np.array([d["category"] for d in m]), np.array([d["source"] for d in m]); G = {"text": (c != "tools") & (c != "agentic"), "glaive": np.char.startswith(s, "glaive"), "hermes": np.char.startswith(s, "hermes"), "agentic": c == "agentic"}
print("| loop against | " + " | ".join(f"{g} ({int(k.sum())})" for g, k in G.items()) + " |\n|---|---|---|---|---|")
for b in ("U", "DM", "DT", "price", "D1"):
    q = [stat([a[k] for a in X["loop"][:len(X[b])]], [a[k] for a in X[b]]) for k in G.values()]; print(f"| {b} | " + " | ".join(f"{v['hl']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] / {v['pooled']:+.1f} / {v['excess']:.2f}" for v in q) + " |")
