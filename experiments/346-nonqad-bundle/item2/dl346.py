#!/usr/bin/env python3
"""dl346.py (colo) -- w346 item 2a: the shards of Qwen/Qwen3.5-35B-A3B (public; same expert geometry as Qwen4-35B-A3B: hidden 2048, expert ff 512, 256 experts, top-8)
that hold the embedding and layers 0-3. Out /data/work/w346/qwen35moe/."""
import json, os, re, urllib.request
from huggingface_hub import hf_hub_download
R = "Qwen/Qwen3.5-35B-A3B"; D = "/data/work/w346/qwen35moe"; os.makedirs(D, exist_ok=True)
idx = json.load(urllib.request.urlopen(f"https://huggingface.co/{R}/resolve/main/model.safetensors.index.json"))["weight_map"]
need = set()
for k, v in idx.items():
    m = re.search(r"model\.language_model\.layers\.(\d+)\.", k)
    if (m and int(m.group(1)) < 4) or "model.language_model.embed_tokens" in k: need.add(v)
for f in ("config.json", "tokenizer.json", "generation_config.json"):
    hf_hub_download(R, f, local_dir=D)
json.dump({k: v for k, v in idx.items()}, open(f"{D}/index.json", "w"))
for f in sorted(need):
    if not os.path.exists(f"{D}/{f}"): hf_hub_download(R, f, local_dir=D); print("got", f, flush=True)
print("DONE", sorted(need))
