#!/usr/bin/env python3
"""rxqsum381.py DIR [DIR ...] -- stage seconds of run_rxqspeed381.sh (rxq's per-tensor profile in <tensor>.K<K>/log.jsonl): per tensor and K the minimum wall over the runs
(the warm one: the first K of a process pays ~3 s of start-up) and that run's stages."""
import collections, glob, json, os, sys
best = {}
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/*.K*/log.jsonl"):
        tag, K = os.path.basename(os.path.dirname(f)).rsplit(".K", 1)
        for l in open(f):
            j = json.loads(l)
            if "rxq" in j and (tag, K) not in best or "rxq" in j and j["rxq"]["wall"] < best[(tag, K)]["wall"]: best[(tag, K)] = j["rxq"]
print("| tensor | K | wall s | trellis[ldlq] | trellis[scale_search] | refit | ldlq (host side) | scaled_ldl | finalize | prepare_hout | other stages | C9 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for (tag, K), r in sorted(best.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
    s = r["stages"]; g = lambda k: s.get(k, 0.0)
    named = ["trellis[ldlq]", "trellis[scale_search]", "refit", "ldlq", "scaled_ldl", "finalize", "prepare_hout"]
    print(f"| {tag} | {K} | {r['wall'] - r.get('save', 0):.2f} | " + " | ".join(f"{g(k):.2f}" for k in named) + f" | {sum(v for k, v in s.items() if k not in named):.2f} | {r.get('c9_s') or 0:.2f} |")
