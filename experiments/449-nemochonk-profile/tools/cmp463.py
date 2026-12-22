#!/usr/bin/env python3 -I
"""cmp463.py A.json B.json -- per prompt: identical text? common-prefix length in characters; summary line."""
import json, sys
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
same = 0
for i, (a, b) in enumerate(zip(A, B)):
    ta = (a.get("reasoning") or "") + "|" + (a.get("content") or ""); tb = (b.get("reasoning") or "") + "|" + (b.get("content") or "")
    n = 0
    while n < min(len(ta), len(tb)) and ta[n] == tb[n]: n += 1
    ok = ta == tb; same += ok
    print(f"prompt {i}: {'IDENTICAL' if ok else 'DIFF'}  len {len(ta)}/{len(tb)}  common prefix {n} chars  {a['prompt_head']!r}")
print(f"SUMMARY: {same}/{len(A)} identical")
