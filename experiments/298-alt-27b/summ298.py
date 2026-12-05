#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""summ298.py RUNS_DIR [LANE ...] -- w298: per-segment table of a lane from its files (fixed.jsonl, train.jsonl, rq-*/result.json): fixed-eval KL (20 k held-out calib qad rows)
at the segment's start, at its end (dense freed tensor for ALT, i.e. BEFORE the re-encode), and at the next segment's start (AFTER the re-encode = per-tensor requant retention),
requant errors, train wall, rows, peak memory."""
import json, os, sys
runs = sys.argv[1]; lanes = sys.argv[2:] or sorted(d for d in os.listdir(runs) if os.path.isdir(f"{runs}/{d}"))
for lane in lanes:
    R = f"{runs}/{lane}"; segs = sorted(int(d[4:]) for d in os.listdir(R) if d.startswith("seg-") and d[4:].isdigit())
    print(f"\n## {lane}")
    print("| seg | tensor | fixed KL start | end of segment | after re-encode (= next start) | retention (after - end) | train KL last | steps | train s | rows/s | peak GiB | requant rel err | rec vs orig (new / released) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    fx = {}
    for i in segs:
        p = f"{R}/seg-{i}/fixed.jsonl"
        fx[i] = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    for i in segs:
        f = fx[i]; start = next((x["kl"] for x in f if x["what"] == "main" and x["step"] == 0), None)
        end = next((x["kl"] for x in reversed(f) if x["what"].startswith("ckpt")), None)
        nxt = next((x["kl"] for x in fx.get(i + 1, []) if x["what"] == "main" and x["step"] == 0), None)
        tj = f"{R}/seg-{i}/train.jsonl"; tr = [json.loads(l) for l in open(tj)] if os.path.exists(tj) else []
        main = [x for x in tr if x["what"] == "main"]
        wall = sum(x["wall"] for x in main); rows = main[-1]["rows"] if main else 0
        rq = f"{R}/rq-{i}/result.json"; r = json.load(open(rq)) if os.path.exists(rq) else {}
        key = r.get("key", "")
        fmt = lambda v, n=5: "—" if v is None else f"{v:.{n}f}"
        ret = None if (end is None or nxt is None) else nxt - end
        print(f"| {i} | {key.split('layers.')[-1].split('.')[0] if key else ''} | {fmt(start)} | {fmt(end)} | {fmt(nxt)} | {fmt(ret)} | {fmt(main[-1]['train_kl'] if main else None)} | {len(main)} | {wall:.0f} | "
              f"{(rows / wall if wall else 0):.0f} | {max([x.get('peak_gib', 0) for x in main], default=0):.1f} | {fmt(r.get('requant_rel_err'), 4)} | "
              f"{fmt(r.get('new_vs_orig'), 4)} / {fmt(r.get('in_record_vs_orig'), 4)} |")
