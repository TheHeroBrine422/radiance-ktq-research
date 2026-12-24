# 468: a fast KL estimate for encoder changes (w481)
Rules: `PREREG.md`. Report: `rad-local/workers/out/w481.md`. box2 work directory `/hero/q27/w481` (`code/` = this folder).
| step | file |
|---|---|
| free documents (VM) | `free481.py` |
| slices G, GT (box2, CPU) | `slice481.py g code/free.json` |
| streams + gradients, one per point (card, ~10 min) | `store481.py store/A --docs g/G.jsonl,g/GT.jsonl`; `store481.py store/B ... --level /data/w436/enc/root --scales scales/w464/root.safetensors` |
| level lists | `mkspecs481.py spec` |
| error x gradient per layer and position (card, ~25 s per level) | `s481.py store/A spec/reenc.json s/A` |
| card policy | `take481.sh SECONDS CMD..` |
