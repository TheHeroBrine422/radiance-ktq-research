import json, sys, statistics as st, collections
for t in ("base-K2.5", "sign-K2.5", "sign-K2.5-ssuh0"):
    c = collections.defaultdict(list)
    for l in open(f"/hero/q27/w473/speed/{t}.jsonl"):
        r = json.loads(l)
        if r["cell"].startswith("warm"): continue
        c[r["cell"]].append((r.get("tok_s") or r.get("tok_s_window"), r["load1"]))
    print(t, {k: (round(st.median(x for x, _ in v), 1), [round(x, 1) for x, _ in v], max(l for _, l in v)) for k, v in c.items()})
