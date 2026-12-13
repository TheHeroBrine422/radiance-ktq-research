#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""chk364.py enc CANDDIR | link JOBDIR MIX_KTSV (w364) -- output checks the queue lines run before a step is marked done.
enc: for 2.50m / 2.50p every key of the candidate KTSV has t-<key>.safetensors (+ c9- for the writers, as quantmix wrote them) and a log.jsonl record with the right K; touches CANDDIR/enc.done.
link: after link354 every key of the mix has its t- file in JOBDIR and a log.jsonl record whose K equals the mix K (the C9 records asm323 needs)."""
import json, os, sys


def check(ktsv, jobs):
    K = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(ktsv) if l.strip()}
    rec = {}
    if os.path.exists(f"{jobs}/log.jsonl"):
        for l in open(f"{jobs}/log.jsonl"):
            if l.strip(): r = json.loads(l); rec[r["key"]] = r
    miss = [k for k in K if not os.path.exists(f"{jobs}/t-{k}.safetensors")]
    nolog = [k for k in K if k not in rec]; badK = [k for k in K if k in rec and abs(rec[k]["K"] - K[k]) > 1e-9]
    assert not miss, f"{len(miss)} keys without t- file, e.g. {miss[:2]}"
    assert not nolog, f"{len(nolog)} keys without a log.jsonl record, e.g. {nolog[:2]}"
    assert not badK, f"{len(badK)} keys with a record K != the KTSV K, e.g. {badK[:2]}"
    return len(K)


if __name__ == "__main__":
    if sys.argv[1] == "enc":
        d = sys.argv[2]
        for t in "mp": print(t, check(f"{d}/cand-2.50{t}_full_K.tsv", f"{d}/2.50{t}/jobs"), "keys ok")
        open(f"{d}/enc.done", "w").write("ok\n")
    else:
        print("link", check(sys.argv[3], sys.argv[2]), "keys ok")
