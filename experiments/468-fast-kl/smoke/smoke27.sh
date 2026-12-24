#!/bin/bash
# smoke27.sh (box2, in line): the 27B with ONE document (the longest of P1, 4096 tokens), all changes: memory and time before the real run
cd /hero/q27/w481; rm -rf w27smoke; mkdir -p w27smoke; python3 - <<P
import json
D=[json.loads(l) for l in open("g27b/P1.jsonl")]; d=max(D,key=lambda d:len(d["tokens"])); open("w27smoke/D.jsonl","w").write(json.dumps(d)+"\n")
P
( while sleep 2; do rocm-smi --showmeminfo vram --json 2>/dev/null | head -c 600; echo; done > w27smoke/vram.log ) & M=$!
timeout 900 python3 -W ignore - <<P
import runpy, sys, atexit, torch
atexit.register(lambda: print("peak GPU GB", torch.cuda.max_memory_allocated() / 2**30, "reserved", torch.cuda.max_memory_reserved() / 2**30))
sys.argv = ["stream481.py", "w27smoke/w", "--model", "/data/q27/models/qwen38-27b-bf16", "--docs", "w27smoke/D.jsonl", "--k", "1", "--point", "spec/point27.json", "--specs", "spec/w27.json", "--out", "w27smoke/s", "--budget", "850"]
sys.path.insert(0, "code"); runpy.run_path("code/stream481.py", run_name="__main__")
P
rc=$?; kill $M; echo "rc $rc"; nice python3 code/agg481.py w27smoke/w w27smoke/s w27smoke/agg.npz; exit $rc
