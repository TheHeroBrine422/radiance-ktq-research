#!/usr/bin/env python3
"""summ380.py FILE.jsonl.. -- aggregate cmp380.py lines: per file, geometric mean / min / max of proxy_ours / proxy_ktq, the identical-tile share, by tensor family."""
import json, sys, math
import collections
for p in sys.argv[1:]:
    rs = [json.loads(l) for l in open(p)]
    print(p, len(rs), "pairs")
    for name, sel in (("all", lambda r: True),):
        g = [r["ratio"] for r in rs if sel(r)]
        print(f"  {name}: ratio geo {math.exp(sum(map(math.log, g))/len(g)):.4f}  min {min(g):.4f}  max {max(g):.4f}  | tiles identical median {sorted(r['tile_share'] for r in rs)[len(rs)//2]*100:.1f}%")
    fam = collections.defaultdict(list)
    for r in rs: fam[r["tag"]].append(r)
    for t, v in fam.items():
        g = [r["ratio"] for r in v]
        print(f"  {t:8s} ratio {' '.join('%.4f' % x for x in g)}   tiles {' '.join('%.1f' % (100 * r['tile_share']) for r in v)}%  last-kt {' '.join('%.0f' % (100 * r['tile_share_last_kt']) for r in v)}%")
