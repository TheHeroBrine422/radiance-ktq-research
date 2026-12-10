#!/usr/bin/env python3
"""ledger338.py REPO_ROOT (VM) -- w338: add the two F2 pools to corpora/pools/ledger.jsonl (idempotent): roles in ledger-roles.json (judge, never trained / selected on) and one `noncalib` line per pool
(ledger_add.py --noncalib). F2 holds no calib document (xgap-holdout + xcorp only), so there are no per-document calib lines."""
import json, subprocess, sys
R = sys.argv[1]; P = f"{R}/corpora/pools"
NOTES = {"cx": "w338 (12-10): F2-CX = xgap-v1 holdout documents no golden / training set / judge / w314 pool ever used (multilingual text / chat, code languages, tool chats, long docs / chats), <= 16,384 tokens; fresh judge pool, halves A / B by document in fresh-1210/cx/halves.json; A decides, B = final verify once",
         "xc": "w338 (12-10): F2-XC = xcorp-v1 documents (calib category mix, no agentic) whose 13-gram windows hit no golden / training token file on box2 (incl. F-CX / F-XC / F-OOD / LC) and no w314 pool document; <= 16,384 tokens; fresh judge pool, halves A / B; A confirms, B = final verify once"}
roles = json.load(open(f"{P}/ledger-roles.json"))
for k, v in NOTES.items():
    roles[f"golden-f338{k}"] = {"role": "judge", "line": "all", "decisions": 0, "note": v + "; never trained / selected on; excluded from any training from now on"}
json.dump(roles, open(f"{P}/ledger-roles.json", "w"), indent=1, ensure_ascii=False)
args = []
for k, v in NOTES.items(): args += ["--noncalib", f"golden-f338{k}", "2026-12-10", v]
subprocess.run([sys.executable, f"{P}/ledger_add.py", f"{P}/ledger-roles.json", f"{P}/pools-v3.json", f"{P}/ledger.jsonl", *args], check=True)
