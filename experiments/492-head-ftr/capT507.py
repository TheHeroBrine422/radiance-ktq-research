#!/usr/bin/env python3
"""capT507.py SELECT.json OUT SET [SET ...]  (box2, one card) -- the bf16 teacher's final-norm hidden states [bf16] at the same rows as
cap507.py's student cache, so every curve / training read can be the exact KL (diag507: the golden's top-512 + tail lumping reads 1.7 % low).
Forward = w476's cap476.py teacher path unchanged (HF Qwen3.5 modules, bf16, sdpa, layer streaming: all documents of the sets pass layer l
before layer l + 1 is loaded; whole documents, one sequence each).  Rows = the golden's scored positions under its gen.u8, positions ascending
(data181.Gold.scored), documents in cap507's order.  OUT/<set>.t.x, OUT/<set>.t.done (row count) last."""
import json, os, sys, time
import numpy as np, torch
Q = "/data/q27"; GOLD = {"calib": f"{Q}/challenge/golden/calib", "tset2": "/hero/q27/queue/ext/gold/tset2"}; MODEL = f"{Q}/models/qwen38-27b-bf16"
SEL, OUT, *SETS = sys.argv[1:]; S = json.load(open(SEL)); cum = np.cumsum([x["rows"] for x in S["train"]]); B = {"s0": (0, 3e5), "s1": (3e5, 1e6), "s2": (1e6, 2e6), "s3": (2e6, 3e6)}
def entries(s):
    if s in ("curve", "final"): return S[s]
    if s == "slice2": return json.load(open("/hero/q27/w507/code/slice2-s4.json"))["docs"]     # RULE-s4 second slice
    a, b = B[s]; st = cum - np.array([x["rows"] for x in S["train"]]); return [x for x, c in zip(S["train"], st) if a <= c < b]
class G:
    def __init__(s, d):
        s.m = json.load(open(f"{d}/kld.json"))["docs"]; s.tok = np.memmap(f"{d}/tokens.i32", np.int32, "r"); s.gen = np.memmap(f"{d}/gen.u8", np.uint8, "r"); s.off = np.concatenate([[0], np.cumsum([x["tokens"] for x in s.m])])
    def ids(s, i): return np.asarray(s.tok[s.off[i]:s.off[i + 1]], np.int64)
    def scored(s, i):
        d = s.m[i]; j = np.arange(d["score_from"], d["tokens"] - 1); r = d["row0"] + j - d["score_from"]; g = np.asarray(s.gen[r[0]:r[-1] + 1]).astype(bool)[r - r[0]] if len(r) else np.zeros(0, bool); return j[g], r[g]
GL = {k: G(v) for k, v in GOLD.items()}; os.makedirs(OUT, exist_ok=True); torch.set_grad_enabled(False)
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
dev = torch.device("cuda:0"); cfg = AutoConfig.from_pretrained(MODEL); t = getattr(cfg, "text_config", cfg); t._attn_implementation = "sdpa"
with init_empty_weights(): tm = M.Qwen3_5TextModel(t)
tm.eval(); idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]; P = "model.language_model."; names = {k[len(P):]: f for k, f in idx.items() if k.startswith(P)}
def load(pre):
    by = {}
    for n, f in names.items():
        if n.startswith(pre): by.setdefault(f, []).append(n)
    for f, ns in by.items():
        with safe_open(f"{MODEL}/{f}", "pt", device="cpu") as h:
            for n in ns: set_module_tensor_to_device(tm, n, dev, value=h.get_tensor(P + n), dtype=torch.bfloat16)
    assert not [n for n, p in tm.named_parameters() if n.startswith(pre) and p.device.type == "meta"]
load("embed_tokens."); load("norm."); tm.rotary_emb.to(dev); t0 = time.time()
D_ = [(s, x) for s in SETS if not os.path.exists(f"{OUT}/{s}.t.done") for x in entries(s)]
if not D_: print("nothing to do"); sys.exit(0)
for s in dict.fromkeys(s for s, _ in D_):
    if os.path.exists(f"{OUT}/{s}.idx.json"):                                   # the student cache's rows must be these rows
        ref = json.load(open(f"{OUT}/{s}.idx.json")); mine = [(x["gold"], x["doc"]) for q, x in D_ if q == s]; assert [(r["gold"], r["doc"]) for r in ref] == mine, s
        for r, (q, x) in zip(ref, [(q, x) for q, x in D_ if q == s]): assert r["rows"] == GL[x["gold"]].scored(x["doc"])[1].tolist(), (s, x)
H = [tm.embed_tokens(torch.from_numpy(GL[x["gold"]].ids(x["doc"]))[None].to(dev)).cpu() for _, x in D_]
for l in range(t.num_hidden_layers):
    load(f"layers.{l}."); ly = tm.layers[l]; lt = t.layer_types[l]
    for i in range(len(H)):
        h = H[i].to(dev); L = h.shape[1]; pid = torch.arange(L, device=dev).view(1, 1, -1).expand(4, 1, -1)
        mk = {"config": t, "inputs_embeds": h, "attention_mask": None, "past_key_values": None, "position_ids": pid[0]}
        mask = M.create_causal_mask(**mk) if lt == "full_attention" else M.create_recurrent_attention_mask(**mk)
        H[i] = ly(h, position_embeddings=tm.rotary_emb(h, pid[1:]), attention_mask=mask, position_ids=pid[0], past_key_values=None).cpu()
    ly.to("meta"); torch.cuda.empty_cache()
    if l % 8 == 7: print(f"layer {l} {time.time() - t0:.0f}s", flush=True)
for s in dict.fromkeys(s for s, _ in D_):
    X = torch.cat([tm.norm(H[i].to(dev))[0][torch.from_numpy(GL[x["gold"]].scored(x["doc"])[0]).to(dev)].cpu() for i, (q, x) in enumerate(D_) if q == s]).contiguous()
    n = sum(len(GL[x["gold"]].scored(x["doc"])[0]) for q, x in D_ if q == s); assert X.shape == (n, 5120), (X.shape, n)
    X.view(torch.int16).numpy().tofile(f"{OUT}/{s}.t.x.part"); os.replace(f"{OUT}/{s}.t.x.part", f"{OUT}/{s}.t.x"); open(f"{OUT}/{s}.t.done", "w").write(str(n)); print("SAVED", s, n, f"{time.time() - t0:.0f} s", flush=True)
print("TEACHER DONE", flush=True)
