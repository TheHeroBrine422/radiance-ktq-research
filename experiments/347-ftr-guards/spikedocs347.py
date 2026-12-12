#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""spikedocs347.py PLAN.json MONITOR.json STEPS [--tag TAG] (w347, box2 CPU) -- spikedocs345 for given steps (comma list, logged step numbers): every segment of
those steps (or only TAG's golden), with golden, doc, tokens a..b of the doc's n, scored rows, the doc's source from its corpus meta, and the token-ID head of the
doc decoded when --decode TOKENIZER_DIR is given (output stays on box2: holds calib / tset ids)."""
import argparse, json, os, sys, types, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("plan"); ap.add_argument("mon"); ap.add_argument("steps"); ap.add_argument("--tag", default=None)
ap.add_argument("--decode", default=None); ap.add_argument("--chars", type=int, default=600)
x = ap.parse_args()
sys.argv = [os.path.join(HERE, "..", "345-critic2", "qad345.py")]
sp = importlib.util.spec_from_file_location("qad345", sys.argv[0]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
Q = m.Q; IN = "/data/q27/w214"; out = "/tmp/spikedocs347"; os.makedirs(out, exist_ok=True)
a = Q.parser().parse_args([out, "--model", "/data/q27/models/qwen38-27b-bf16", "--level", f"{IN}/lv/2.50/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", "/data/q27/challenge/golden/calib",
    "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--Q", "8192", "--V", "2", "--budgets", "2e6", "--seed", "1001",
    "--fixed-eval", "0", "--fe-docs", x.mon, "--fe-every", "25", "--cap", "262144", "--plan231", x.plan, "--lr", "1e-4"])
d = types.SimpleNamespace(rank=0, world=1, local=0, barrier=lambda: None, allsum=lambda v: v)
P = m.build_data(a, d, lambda s, *_: None); C, steps = P["C"], P["steps"]
tok = None
if x.decode:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(x.decode)
meta = {}
for k in [int(s) for s in x.steps.split(",")]:
    print(f"step {k}:")
    for sid, segs in enumerate(steps[k - 1]):
        for it, sa, sb in segs:
            gi, i, n = C.items[it][:3]; g = C.g[gi]
            if x.tag and C.tags[gi] != x.tag: continue
            if g.d not in meta:
                f = os.path.join(g.d, "corpus.meta.jsonl"); meta[g.d] = [json.loads(l) for l in open(f)] if os.path.exists(f) else None
            src = meta[g.d][i] if meta[g.d] and i < len(meta[g.d]) else {}
            rows = len(g.scored(i, sa, sb)[0])
            print(f"  stream {sid}: {g.name}:{i} tokens {sa}-{sb} of {n} (doc {g.ntok(i)} tokens), scored rows {rows}, branch {getattr(C, 'branch', {}).get(it)}, "
                  f"meta {json.dumps({kk: v for kk, v in src.items() if kk in ('source', 'id', 'lang', 'kind', 'turns', 'type', 'name')})}")
            if tok is not None:
                print("    head: " + repr(tok.decode(list(g.ids(i, 0, min(n, 400))))[:x.chars]))
