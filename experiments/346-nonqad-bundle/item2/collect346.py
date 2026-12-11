#!/usr/bin/env python3
"""collect346.py (colo, CPU) -- w346 item 2a: per-document, per-(layer, expert) routing statistics of the first 4 layers of Qwen3.5-35B-A3B
(hidden 2048, expert ff 512, 256 experts, top-8: the geometry of Qwen4-35B-A3B) on a seeded mix of xcorp-v1 documents (public-derived, statistics use allowed).
For every document and expert: n = routed tokens, Ew = sum w^2 ||y||^2 (router weight squared times the expert's down-projection output energy: the error energy
a relative weight error of that expert injects into the residual), Ey = sum ||y||^2, Wsum = sum w, Ex = sum ||x||^2.
  collect346.py OUT_NPZ --docs N [--seed 346] [--maxtok 2048] [--threads 32]"""
import argparse, glob, json, os, random, sys, time
import numpy as np, torch
from safetensors import safe_open
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--docs", type=int, default=700); ap.add_argument("--seed", type=int, default=346)
ap.add_argument("--maxtok", type=int, default=2048); ap.add_argument("--threads", type=int, default=32); ap.add_argument("--layers", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
D = "/data/work/w346/qwen35moe"; X = "/data/xcorp/v1"
from transformers import AutoConfig
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
cfg = AutoConfig.from_pretrained(D); tc = cfg.text_config; tc.num_hidden_layers = a.layers; tc.layer_types = tc.layer_types[:a.layers]
tc.use_cache = False
model = M.Qwen3_5MoeTextModel(tc).float().eval()
idx = json.load(open(f"{D}/index.json")); sd_keys = set(model.state_dict().keys()); got = set()
files = {}
for k, f in idx.items():
    if k.startswith("model.language_model."):
        kk = k[len("model.language_model."):]
        if kk in sd_keys: files.setdefault(f, []).append((k, kk))
sd = {}
for f, lst in files.items():
    with safe_open(f"{D}/{f}", "pt") as fh:
        for k, kk in lst: sd[kk] = fh.get_tensor(k).float(); got.add(kk)
missing = sorted(sd_keys - got); print("missing", missing[:8], len(missing), flush=True)
model.load_state_dict(sd, strict=False); del sd
NE = tc.num_experts; L = a.layers
for i, lay in enumerate(model.layers): lay.mlp.experts._lid = i
cur = {"doc": 0}; ST = None
def fwd(self, hidden_states, top_k_index, top_k_weights):
    l = self._lid; d = cur["doc"]
    out = torch.zeros_like(hidden_states)
    flat = top_k_index.reshape(-1)
    cnt = torch.bincount(flat, minlength=NE + 1)
    for e in torch.nonzero(cnt[:NE]).flatten().tolist():
        tok, pos = torch.where(top_k_index == e)
        x = hidden_states[tok]
        g, u = torch.nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
        y = torch.nn.functional.linear(self.act_fn(g) * u, self.down_proj[e])
        w = top_k_weights[tok, pos]
        ey = (y * y).sum(-1)
        ST["n"][d, l, e] += len(tok); ST["Ew"][d, l, e] += float((w * w * ey).sum()); ST["Ey"][d, l, e] += float(ey.sum())
        ST["Ws"][d, l, e] += float(w.sum()); ST["Ex"][d, l, e] += float((x * x).sum())
        out.index_add_(0, tok, (y * w[:, None]).to(out.dtype))
    return out
M.Qwen3_5MoeExperts.forward = fwd
# ---- documents: seeded, proportional to xcorp-v1 category token shares (docs/CORPORA.md), cut to --maxtok
SRC = {"agentic": (12.1, ["swe-rebench-openhands", "nemotron-swe", "swe-smith"]), "code": (12.0, ["stackv2-edu", "the-stack-smol-xl"]),
       "web": (10.8, ["fineweb-edu"]), "reasoning": (8.4, ["openthoughts3", "smoltalk2__multi-turn-reasoning", "smoltalk2__s1k"]),
       "chat": (8.4, ["wildchat", "smoltalk2__everyday", "smoltalk2__systemchats"]),
       "multilingual": (7.5, ["fineweb2-hq__fra_Latn", "fineweb2-hq__deu_Latn", "fineweb2-hq__cmn_Hani", "fineweb2-hq__rus_Cyrl", "fineweb2-hq__spa_Latn", "fineweb2-hq__jpn_Jpan", "fineweb2-hq__arb_Arab", "smoltalk2__multilingual"]),
       "science": (7.2, ["arxiv", "peS2o", "pubmed"]), "books": (6.6, ["gutenberg", "pg19", "libretexts"]), "math": (6.0, ["finemath-4plus"]),
       "tools": (3.8, ["hermes-fc", "glaive-fc-v2", "when2call"]), "encyclopedic": (3.6, ["wikimedia"]), "qa": (3.6, ["stackexchange"]), "legal": (1.2, ["caselaw"])}
rng = random.Random(a.seed); tot = sum(v[0] for v in SRC.values()); picks = []
def sample_line(fn):
    sz = os.path.getsize(fn)
    with open(fn, "rb") as f:
        f.seek(rng.randrange(max(sz - 200000, 1))); f.readline(); l = f.readline()
        return json.loads(l) if l.strip() else None
from tokenizers import Tokenizer
tok = Tokenizer.from_file(f"{D}/tokenizer.json")
docs = []
while len(docs) < a.docs:
    cat = rng.choices(list(SRC), weights=[v[0] for v in SRC.values()])[0]; src = rng.choice(SRC[cat][1])
    fn = f"{X}/{src}.jsonl"
    if not os.path.exists(fn): continue
    j = sample_line(fn)
    if not j or not j.get("prompt"): continue
    ids = tok.encode(j["prompt"], add_special_tokens=False).ids[:a.maxtok]
    if len(ids) < 64: continue
    docs.append({"cat": cat, "src": src, "ids": ids})
print("docs", len(docs), "tokens", sum(len(d["ids"]) for d in docs), flush=True)
ST = {k: np.zeros((len(docs), L, NE), np.float64) for k in ("n", "Ew", "Ey", "Ws", "Ex")}
t0 = time.time(); ntok = 0
for i, d in enumerate(docs):
    cur["doc"] = i
    ids = torch.tensor([d["ids"]]); model(input_ids=ids, use_cache=False); ntok += len(d["ids"])
    if i % 20 == 0: print(f"doc {i}/{len(docs)} tok {ntok} {ntok / (time.time() - t0):.0f} tok/s", flush=True)
np.savez_compressed(a.out + ".part.npz", **ST, cat=np.array([d["cat"] for d in docs]), src=np.array([d["src"] for d in docs]), ntok=np.array([len(d["ids"]) for d in docs]))
os.rename(a.out + ".part.npz", a.out); print("DONE", time.time() - t0, flush=True)
