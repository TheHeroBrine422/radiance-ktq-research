#!/usr/bin/env python3
"""ledger314.py REPO_ROOT (VM) -- w314: add the three fresh pools to corpora/pools/ledger.jsonl (idempotent): the roles in ledger-roles.json, one `noncalib` line per pool (ledger_add.py --noncalib),
and one line per calib document of F-CX (doc index, use golden-f314cx, role judge, scored range 0..tokens-1 of the cut document)."""
import json, os, subprocess, sys
R = sys.argv[1]; P = f"{R}/corpora/pools"; F = f"{P}/fresh-1208"
NOTES = {"cx": "w314 (12-08): F-CX = 300 docs: 115 calib verify_v31 docs (never trained on by the V3.1 finals; fewest ledger uses of the 209 not in ver4 / final-c3) + 185 xgap-v1 holdout docs no golden / training set / judge ever used; <= 16,384 tokens; fresh judge pool, halves A / B by document in fresh-1208/cx/halves.json",
         "xc": "w314 (12-08): F-XC = 304 xcorp-v1 docs (calib category mix, no agentic: all xcorp agent sessions were trained on through xgap) whose 13-gram windows hit no golden / training token file on box2; <= 16,384 tokens; fresh judge pool, halves A / B",
         "ood": "w314 (12-08): F-OOD = 300 docs from new public sources (mC4 non-English 25-30 languages, Rosetta Code, NuminaMath-LEAN Lean 4 proofs, Codeforces-CoTs, Toucan / ToolACE tool-use chats, Public Domain Review essays + Python PEPs); <= 16,384 tokens; fresh judge pool, halves A / B"}
roles = json.load(open(f"{P}/ledger-roles.json"))
for k, v in NOTES.items():
    roles[f"golden-f314{k}"] = {"role": "judge", "line": "all", "decisions": 0, "note": v + "; never trained / selected on; excluded from any training from now on"}
json.dump(roles, open(f"{P}/ledger-roles.json", "w"), indent=1, ensure_ascii=False)
args = []
for k, v in NOTES.items(): args += ["--noncalib", f"golden-f314{k}", "2026-12-08", v]
subprocess.run([sys.executable, f"{P}/ledger_add.py", f"{P}/ledger-roles.json", f"{P}/pools-v3.json", f"{P}/ledger.jsonl", *args], check=True)
pool = json.load(open(f"{P}/pools-v3.json"))["pool"]
have = {(json.loads(l)["doc"], json.loads(l)["use"]) for l in open(f"{P}/ledger.jsonl")}
rows = []
for l in open(f"{F}/cx/manifest.jsonl"):
    d = json.loads(l)
    if d.get("part") != "calib" or (d["calib_idx"], "golden-f314cx") in have: continue
    r = roles["golden-f314cx"]
    rows.append({"doc": d["calib_idx"], "use": "golden-f314cx", "role": r["role"], "line": r["line"], "decisions": 0, "from": 0, "to": d["tokens"] - 1, "date": "2026-12-08", "note": r["note"]})
with open(f"{P}/ledger.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(f"calib docs added: {len(rows)}")
