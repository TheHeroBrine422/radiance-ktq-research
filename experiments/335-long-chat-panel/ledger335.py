#!/usr/bin/env python3
"""ledger335.py REPO_ROOT (VM) -- w335: ledger entries (idempotent): the long-chat panel LC (use golden-f335lc, role judge, a `noncalib` line: it reads no calib document) and the 26 calib wildchat
documents of the P1 coverage rows (use qad335-lc, role train, one line per document: doc index, first 8,192 tokens)."""
import json, os, subprocess, sys
R = sys.argv[1]; P = f"{R}/corpora/pools"; F = f"{P}/lc-1210"
NOTES = {"golden-f335lc": "w335 (12-10): LC = 40 public WildChat multi-turn chats (>= 5 assistant turns, <= 16,384 tokens, original assistant text; 22 xgap-v1 holdout docs never used + 18 xcorp-v1 wildchat docs whose 13-gram windows hit no golden / training token file), "
                          "halves LC-A / LC-B by document in corpora/pools/lc-1210/halves.json; fresh judge pool, never trained / selected on",
         "qad335-lc": "w335 (12-10): P1 coverage rows: 26 calib wildchat chats with >= 3 scored turns from the qad / fit / search pools (not train214, never verify), first 8,192 tokens, trained as 2 extra copies (4.8 % of a 2 M-row FTR arm)"}
roles = json.load(open(f"{P}/ledger-roles.json"))
roles["golden-f335lc"] = {"role": "judge", "line": "all", "decisions": 0, "note": NOTES["golden-f335lc"]}
roles["qad335-lc"] = {"role": "train", "line": "v3.1", "decisions": 0, "note": NOTES["qad335-lc"]}
json.dump(roles, open(f"{P}/ledger-roles.json", "w"), indent=1, ensure_ascii=False)
subprocess.run([sys.executable, f"{P}/ledger_add.py", f"{P}/ledger-roles.json", f"{P}/pools-v3.json", f"{P}/ledger.jsonl", "--noncalib", "golden-f335lc", "2026-12-10", NOTES["golden-f335lc"]], check=True)
have = {(json.loads(l)["doc"], json.loads(l)["use"]) for l in open(f"{P}/ledger.jsonl")}
docs = json.load(open(f"{F}/lc-train-docs.json")); rows = []
for d in docs:
    if (d, "qad335-lc") in have: continue
    rows.append({"doc": d, "use": "qad335-lc", "role": "train", "line": "v3.1", "decisions": 0, "from": 0, "to": 8191, "date": "2026-12-10", "note": NOTES["qad335-lc"]})
with open(f"{P}/ledger.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(f"calib docs added: {len(rows)}")
