#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""energy327.py MODEL DOCS OUT [--docs N] [--max-len T] [--threads N] (w327, #313) -- per decoder layer, the output energy
(sum over tokens of ||y||^2, f32) of the token mixer (self_attn / linear_attn) and of the MLP, i.e. what each sublayer adds to the
residual stream, on the bf16 model (CPU) over the first N documents of DOCS (jsonl {idx, prompt}: fit-pool calib docs, first in file order), each cut to T tokens.
Out: JSON {layers: [{layer, type, mix, mlp, share_mix, share_mlp}], tokens, docs}. Restartable per document (OUT.part.jsonl)."""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("docs_file"); ap.add_argument("out")
ap.add_argument("--docs", type=int, default=8); ap.add_argument("--max-len", type=int, default=1024); ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args()
import torch
torch.set_num_threads(a.threads)
from transformers import AutoTokenizer, AutoModelForCausalLM

docs = {}
for line in open(a.docs_file):
    r = json.loads(line); docs[r["idx"]] = r["prompt"]
fit = list(docs)[:a.docs]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
model.eval()
lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
layers = lm.layers
acc = {}


def hook(l, kind):
    def h(mod, inp, out):
        y = out[0] if isinstance(out, tuple) else out
        acc[(l, kind)] = acc.get((l, kind), 0.0) + float(y.float().pow(2).sum())
    return h


types = []
for l, layer in enumerate(layers):
    mix = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
    types.append("attn" if hasattr(layer, "self_attn") else "gdn")
    mix.register_forward_hook(hook(l, "mix")); layer.mlp.register_forward_hook(hook(l, "mlp"))
part = a.out + ".part.jsonl"
done = {json.loads(x)["doc"]: json.loads(x) for x in open(part)} if os.path.exists(part) else {}
for d in fit:
    if d in done: continue
    acc.clear(); t0 = time.time()
    ids = tok(docs[d], return_tensors="pt", add_special_tokens=False).input_ids[:, :a.max_len]
    with torch.no_grad(): lm(input_ids=ids, use_cache=False)
    rec = {"doc": d, "tokens": int(ids.shape[1]), "mix": [acc[(l, "mix")] for l in range(len(layers))], "mlp": [acc[(l, "mlp")] for l in range(len(layers))]}
    with open(part, "a") as f: f.write(json.dumps(rec) + "\n")
    done[d] = rec; print(f"doc {d} {rec['tokens']} tok {time.time() - t0:.0f}s", flush=True)
n = sum(r["tokens"] for r in done.values())
L = []
for l in range(len(layers)):
    m = sum(r["mix"][l] for r in done.values()) / n; p = sum(r["mlp"][l] for r in done.values()) / n
    L.append({"layer": l, "type": types[l], "mix": m, "mlp": p, "share_mix": m / (m + p), "share_mlp": p / (m + p)})
json.dump({"docs": sorted(done), "tokens": n, "layers": L}, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
print("ENERGY327 DONE", n, "tokens")
