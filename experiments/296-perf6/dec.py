#!/usr/bin/env python3
"""w296 dec.py GLOB... -- (remote or VM) per bench61 jsonl: the timed rows' server ms a decode step (decode / batch units) and prefill tok/s"""
import sys, json, glob, statistics as st
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(pat)):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        out = []
        for kind in ("decode", "batch", "prefill"):
            for key in sorted({(r.get("ctx"), r.get("batch")) for r in rows if r.get("kind") == kind}, key=str):
                v = [r for r in rows if r.get("kind") == kind and (r.get("ctx"), r.get("batch")) == key and not r.get("warmup")]
                if kind == "prefill":
                    x = [r.get("prefill_tok_s") or r.get("srv_prefill_tok_s") for r in v]
                    x = [y for y in x if y]
                else:
                    x = [r["srv_ms_per_decode_step"] for r in v if r.get("srv_ms_per_decode_step")]
                if x:
                    out.append(f"{kind}{key[0] if kind != 'batch' else key[1]}={st.median(x):.3f}" + ("" if kind == "prefill" else f"(n{len(x)})"))
        print(f.split("/")[-1].replace(".jsonl", ""), " ".join(out))
