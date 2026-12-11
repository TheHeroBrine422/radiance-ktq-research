#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dl344.py OUTDIR SHARD... (colo) -- w344: download WildChat-4.8M parquet shards (public, ODC-BY) at the revision xgap-v1 used, keeping only the multi-turn
conversations (>= 3 user turns, not toxic / redacted, user-first alternating roles) as OUTDIR/shard<N>.jsonl (conversation_hash, language, user turns, the original assistant turns
only for the dedup check). Restartable (.part then renamed)."""
import json, os, sys
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REV = "c827c6df8fcf008219ffaffa4d1dd77491099367"
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for s in sys.argv[2:]:
    dst = f"{out}/shard{s}.jsonl"
    if os.path.exists(dst): print(dst, "exists"); continue
    p = hf_hub_download("allenai/WildChat-4.8M", f"data/train-{int(s):05d}-of-00086.parquet", repo_type="dataset", revision=REV, local_dir=f"{out}/hf")
    pf = pq.ParquetFile(p); n = k = 0
    with open(dst + ".part", "w") as f:
        for b in pf.iter_batches(batch_size=2000, columns=["conversation_hash", "conversation", "language", "toxic", "redacted"]):
            for r in b.to_pylist():
                n += 1
                if r["toxic"] or r["redacted"]: continue
                msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in r["conversation"] if m.get("role") in ("user", "assistant")]
                if len(msgs) < 6 or any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)): continue
                if sum(len(m["content"]) for m in msgs if m["role"] == "assistant") < 300: continue
                f.write(json.dumps({"hash": r["conversation_hash"], "lang": r["language"], "msgs": msgs}, ensure_ascii=False) + "\n"); k += 1
    os.replace(dst + ".part", dst); print(s, "rows", n, "kept", k, flush=True)
    os.remove(p)
