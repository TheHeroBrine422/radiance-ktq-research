#!/usr/bin/env python3
"""offdocs491.py get REGISTRY XCORP_DIR OUT.jsonl (colo) | render IN.jsonl TOKENIZER OUTDIR (box2): the glaive / hermes fit and judge packs as the template
renders them with enable_thinking=False -> OUTDIR/corpus.jsonl (pack order) and off.json {id: [sha, tokens]}."""
import hashlib, json, os, sys

PACKS = ("glaive-fit1", "glaive-judge1", "hermes-fit1", "hermes-judge1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import packs  # noqa: E402

if sys.argv[1] == "get":
    with open(sys.argv[4], "w") as o:
        for n in PACKS:
            for d in packs.pack(n, sys.argv[3], registry=sys.argv[2]):
                o.write(json.dumps({"id": d["id"], "pack": n, "source": "hermes-fc" if n.startswith("hermes") else "glaive-fc-v2", "prompt": d["prompt"]}) + "\n")
else:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(sys.argv[3]); out = sys.argv[4]; os.makedirs(out, exist_ok=True); info = {}
    with open(f"{out}/corpus.jsonl", "w") as o:
        for line in open(sys.argv[2]):
            d = json.loads(line); p = packs.render_thinking_off(d["prompt"], tk)
            assert p != d["prompt"] and "Reasoning effort is set to" not in p, d["id"]
            info[d["id"]] = [hashlib.sha256(p.encode()).hexdigest()[:16], len(tk.encode(p, add_special_tokens=False))]
            o.write(json.dumps({"prompt": p, "source": d["source"], "score_from": 0, "id": d["id"]}) + "\n")
    json.dump(info, open(f"{out}/off.json", "w"))
    print(len(info), "documents,", sum(v[1] for v in info.values()), "tokens, max", max(v[1] for v in info.values()))
