#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ledger342.py REPO_ROOT (VM) -- w342: add LD to corpora/pools/ledger.jsonl (idempotent): role in ledger-roles.json (judge, never trained / selected on) and one `noncalib` line (ledger_add.py --noncalib).
LD holds no calib document (public long documents / traces / repos only), so there are no per-document calib lines."""
import json, subprocess, sys
R = sys.argv[1]; P = f"{R}/corpora/pools"
NOTE = ("w342 (12-11): LD = long-document judge slice, 60 fresh public documents of 66,912-204,891 tokens (capped at 205k: radiance TP2 KV pool 209,872) (long agent traces / sessions, naturally long WildChat chats, public git repos as long code, "
        "books, long math / technical documents), 13-gram-deduplicated against calib, public, xcorp-v1, xgap-v1 and every golden / training token file on box2 (52 files); fresh-1210/ld/halves.json; "
        "A decides / gates (training decisions also read LD-A, user rule 12-10), B = final verify once; never trained / selected on")
roles = json.load(open(f"{P}/ledger-roles.json"))
roles["golden-f342ld"] = {"role": "judge", "line": "all", "decisions": 0, "note": NOTE + "; excluded from any training from now on"}
json.dump(roles, open(f"{P}/ledger-roles.json", "w"), indent=1, ensure_ascii=False)
subprocess.run([sys.executable, f"{P}/ledger_add.py", f"{P}/ledger-roles.json", f"{P}/pools-v3.json", f"{P}/ledger.jsonl", "--noncalib", "golden-f342ld", "2026-12-11", NOTE], check=True)
