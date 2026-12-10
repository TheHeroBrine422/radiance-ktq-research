#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""comp331.py -- FTR training mix (qad323 data: w214 chunks + calib train214, first 8192 tokens, gen-masked) by type, aggregated only
(raw/feat331.json holds per-document features incl. agent traces and stays off git), vs the F-CX A recurring-bad documents."""
import json, numpy as np
d = json.load(open("raw/feat331.json")); T = d["train"]; tot = sum(x["rows"] for x in T)
CH = {"chat", "tools", "agentic", "reasoning"}
def chat(x): return x.get("category") in CH or x.get("kind") == "chat"
def src(x): s = (x.get("source") or ""); return "agent traces (pi-sessions)" if s.startswith("pi-") else s.split("/")[0]
print("| training rows | docs | gen rows | share |\n|---|---|---|---|")
def row(lab, S): print(f"| {lab} | {len(S)} | {sum(x['rows'] for x in S)} | {100 * sum(x['rows'] for x in S) / tot:.2f} % |")
row("all", T); row("text (non-chat)", [x for x in T if not chat(x)]); row("agent traces", [x for x in T if src(x).startswith("agent")])
C = [x for x in T if chat(x) and not src(x).startswith("agent")]
row("chat-format, not traces", C)
row("  wildchat", [x for x in C if src(x) == "wildchat"]); row("  oasst2", [x for x in C if src(x) == "oasst2"])
row("  >= 3 scored turns", [x for x in C if x["segs"] >= 3]); row("  >= 5 scored turns", [x for x in C if x["segs"] >= 5])
row("  >= 5 scored turns, teacher NLL >= 0.6", [x for x in C if x["segs"] >= 5 and x["nll"] >= 0.6])
print(f"\n- chat (not traces) rows past token 2048: {int(sum(x['rows'] * x['late_share'] for x in C))} ({100 * sum(x['rows'] * x['late_share'] for x in C) / tot:.2f} % of all rows)")
w = [x for x in C if src(x) == "wildchat"]
print(f"- wildchat training docs: teacher NLL per doc p10 / p50 / p90 = {', '.join(f'{v:.2f}' for v in np.percentile([x['nll'] for x in w], [10, 50, 90]))}; scored turns max {max(x['segs'] for x in w)}")
E = d["eval"]["cx"]; bad = ("f314-cx-0033", "f314-cx-0037", "f314-cx-0046", "f314-cx-0049")
print("\n| F-CX A doc | scored rows | scored turns | rows past 2048 | teacher NLL | teacher entropy | chat training docs with >= as many turns and NLL >= 0.6 |\n|---|---|---|---|---|---|---|")
for f in sorted(E.values(), key=lambda f: f["xg_id"]):
    if f["cell"] == "long-chat" and f["source"].startswith("wildchat"):
        n = sum(1 for x in C if x["segs"] >= f["segs"] and x["nll"] >= 0.6)
        print(f"| {f['xg_id']}{' (bad)' if f['xg_id'] in bad else ''} | {f['rows']} | {f['segs']} | {100 * f['late_share']:.0f} % | {f['nll']:.2f} | {f['ent']:.2f} | {n} |")
