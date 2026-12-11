#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ledger344.py REPO_ROOT PLAN_DIR (VM; PLAN_DIR = a copy of box2's plan dir with ids/ and calib-tokens344.json) -- w344: document-use ledger lines of the big FTR run's training data (idempotent through ledger_add.py's (doc, use) skip):
  * `ftr344-train` (role train): every calib document the plans may train (PLAN_DIR/ids/*-calib.json and *-calibdeep.json, union over rounds + heal; pools-v3 qad / fit / search minus the verify pool, the 64 monitor docs and
    the dedup exclusions); `ftr344-monitor` (role monitor): the 64 fixed-eval monitor docs (never trained).
  * one `noncalib` line `golden-f344mt` (role train): the multi-turn stratum (WildChat user turns, Qwen4- / 27B-written assistant turns), public data, no calib document.
Lines carry from 0 to the document's last row (documents are trained whole)."""
import glob, json, os, subprocess, sys

R, PD = sys.argv[1:3]; P = f"{R}/corpora/pools"
roles = json.load(open(f"{P}/ledger-roles.json"))
roles["ftr344-train"] = {"role": "train", "line": "v3.1", "decisions": 0, "note": "w344 (12-11): big long-context FTR run (INDEX #332): calib qad / fit / search docs of the finals' corpus minus verify, the monitor docs and judge-overlap exclusions (scored 13-gram windows >= 50 % in one judge group); whole documents, rounds + heal"}
roles["ftr344-monitor"] = {"role": "monitor", "line": "v3.1", "decisions": 0, "note": "w344 (12-11): 64 calib qad-pool documents held out of every FTR round / heal as the in-trainer fixed-eval monitor (10 multi-turn chats, 6 other wildchat, the rest stratified by source); never trained"}
NOTE = "w344 (12-11): multi-turn training stratum: public WildChat-4.8M user turns (fresh shards, 13-gram deduplicated against calib / public / xcorp / xgap and every golden), assistant turns rewritten by the local Qwen4 (arm F) and by the IQ6R-V4 27B (arm S), thinking off; bf16 golden; trained in the big FTR run, never a judge"
roles["golden-f344mt"] = {"role": "train", "line": "v3.1", "decisions": 0, "note": NOTE}
json.dump(roles, open(f"{P}/ledger-roles.json", "w"), indent=1, ensure_ascii=False)

have = {(json.loads(l)["doc"], json.loads(l)["use"]) for l in open(f"{P}/ledger.jsonl")}
train = set()
for f in glob.glob(f"{PD}/ids/*-calib.json") + glob.glob(f"{PD}/ids/*-calibdeep.json"): train |= {int(x) for x in json.load(open(f))}
mon = {int(x) for x in json.load(open(f"{PD}/ids/monitor344.json"))}
toks = json.load(open(f"{PD}/calib-tokens344.json"))               # {calib doc index: tokens} (box2: calib golden kld.json)
out = []
for use, ids in (("ftr344-train", sorted(train)), ("ftr344-monitor", sorted(mon))):
    r = roles[use]
    for i in ids:
        if (i, use) in have: continue
        out.append({"doc": i, "use": use, "role": r["role"], "line": r["line"], "decisions": r["decisions"], "from": 0, "to": toks[str(i)] - 1, "date": "2026-12-11", "note": r["note"]})
with open(f"{P}/ledger.jsonl", "a") as fh:
    for o in out: fh.write(json.dumps(o) + "\n")
print("calib lines added:", len(out), "train docs", len(train), "monitor docs", len(mon))
subprocess.run([sys.executable, f"{P}/ledger_add.py", f"{P}/ledger-roles.json", f"{P}/pools-v3.json", f"{P}/ledger.jsonl", "--noncalib", "golden-f344mt", "2026-12-11", NOTE], check=True)
