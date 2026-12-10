#!/usr/bin/env python3
"""same332.py RES_DIR TAG_A TAG_B -- repeat-run noise read: how many prompts produced identical text / identical step counts in two runs of one config; per-prompt AL difference."""
import json, os, statistics, sys
R, A, B = sys.argv[1:4]
ld = lambda t, f: {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(R, t, f)) if l.strip()}
ra, rb, ga, gb = ld(A, "raw.jsonl"), ld(B, "raw.jsonl"), ld(A, "gen.jsonl"), ld(B, "gen.jsonl")
ids = [i for i in ra if i in rb and "error" not in ra[i] and "error" not in rb[i]]
tc = lambda g: [(c["function"]["name"], c["function"]["arguments"]) for c in (g["tool_calls"] or [])]     # tool-call ids are random per request
same_txt = sum(1 for i in ids if ga[i]["content"] == gb[i]["content"] and tc(ga[i]) == tc(gb[i]))
same_steps = sum(1 for i in ids if ra[i]["steps"] == rb[i]["steps"])
d = [ra[i]["decode_tokens"] / ra[i]["steps"] - rb[i]["decode_tokens"] / rb[i]["steps"] for i in ids]
print(f"{A} vs {B}: {len(ids)} prompts, identical text {same_txt}, identical decode steps {same_steps}, per-prompt AL diff mean {statistics.fmean(d):+.4f} sd {statistics.pstdev(d):.4f} max|d| {max(abs(x) for x in d):.3f}")
