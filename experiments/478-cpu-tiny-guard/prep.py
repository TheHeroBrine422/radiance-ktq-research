# SPDX-License-Identifier: GPL-3.0-or-later
"""prep.py MODEL_DIR TEXT.parquet PACK: everything an encode + KL read needs, once per model: the trunk linears as the
tool's checkpoint, their input Hessians, output-Hessian diagonals, MLP-input rows for swj, the evaluation tokens and the
original model's log-probabilities. Calibration and evaluation documents are disjoint."""
import sys, os, json, struct
import numpy as np, torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

mdir, text, out = sys.argv[1:4]
T, N_EVAL, N_CAL, BS = 512, 128, 384, 8
torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("PREP_THREADS", "8")))
os.makedirs(out + "/ckpt", exist_ok=True); os.makedirs(out + "/hess", exist_ok=True); os.makedirs(out + "/hout", exist_ok=True); os.makedirs(out + "/acts", exist_ok=True)

def st(path, tensors, meta=None):
    h, off, blobs = {}, 0, []
    if meta: h["__metadata__"] = meta
    for name, a in tensors.items():
        b = np.ascontiguousarray(a, np.float32).tobytes(); h[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    j = json.dumps(h, separators=(",", ":")).encode()
    with open(path + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j)
        for b in blobs: f.write(b)
    os.replace(path + ".part", path)

if os.path.exists(mdir + "/tokenizer.model"):   # llama-68m: sentencepiece only
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=mdir + "/tokenizer.model"); bos = sp.bos_id()
    encode = lambda s: sp.encode(s)
else:
    tok = AutoTokenizer.from_pretrained(mdir); bos = None
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
docs = pd.read_parquet(text)["text"].tolist()
order = np.random.default_rng(1234).permutation(len(docs))
ids = []
for i in order:
    t = encode(docs[i][:20000])
    if len(t) >= T:
        ids.append((int(i), [bos] + t[:T - 1] if bos is not None else t[:T]))
    if len(ids) == N_EVAL + N_CAL: break
ev = torch.tensor([x for _, x in ids[:N_EVAL]]); cal = torch.tensor([x for _, x in ids[N_EVAL:]])
json.dump({"eval_docs": [i for i, _ in ids[:N_EVAL]], "calib_docs": [i for i, _ in ids[N_EVAL:]], "T": T}, open(out + "/docs.json", "w"))
np.save(out + "/eval.npy", ev.numpy())

model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32, attn_implementation="sdpa").eval()
targets = []
for name, m in model.named_modules():
    if isinstance(m, torch.nn.Linear) and ".layers." in name:
        leaf = name.split(".")[-1]
        fam = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_o", "query_key_value": "attn_qkv", "dense": "attn_o",
               "gate_proj": "mlp_gate", "up_proj": "mlp_up", "down_proj": "mlp_down", "dense_h_to_4h": "mlp_up1", "dense_4h_to_h": "mlp_down"}[leaf]
        n, k = m.weight.shape
        assert n % 128 == 0 and k % 128 == 0, (name, n, k)
        targets.append({"key": name, "n": n, "k": k, "family": fam, "layer": int(name.split(".layers.")[1].split(".")[0]),
                        "sigma": 0.005 if fam in ("attn_q", "attn_k", "attn_v", "attn_qkv") else 0.025, "tile_cd": fam == "attn_q"})
assert targets
W = {t["key"] + ".weight": model.get_submodule(t["key"]).weight.detach().numpy() for t in targets}
st(out + "/ckpt/m.safetensors", W)
json.dump({"weight_map": {k: "m.safetensors" for k in W}}, open(out + "/ckpt/model.safetensors.index.json", "w"))

H = {t["key"]: torch.zeros(t["k"], t["k"], dtype=torch.float64) for t in targets}
D = {t["key"]: torch.zeros(t["n"], dtype=torch.float64) for t in targets}
rows = {t["key"]: [] for t in targets if t["family"] == "mlp_gate"}
g = torch.Generator().manual_seed(7)
for p in model.parameters(): p.requires_grad_(False)
model.get_input_embeddings().weight.requires_grad_(True)
def hook(key):
    def f(mod, inp, outp):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
        H[key] += (x.T @ x).double()
        if key in rows: rows[key].append(x[torch.randperm(len(x), generator=g)[:len(x) * 6 // (N_CAL * T // 1024) // 6 + 90]].clone())
        def back(d): D[key].add_((d.reshape(-1, d.shape[-1]).double() ** 2).sum(0))
        outp.register_hook(back)
    return f
hs = [model.get_submodule(t["key"]).register_forward_hook(hook(t["key"])) for t in targets]
for s in range(0, len(cal), BS):
    x = cal[s:s + BS]
    logits = model(input_ids=x, use_cache=False).logits
    with torch.no_grad():
        p = torch.softmax(logits.detach(), -1).reshape(-1, logits.shape[-1])
        y = torch.multinomial(p, 1, generator=g)[:, 0]
    torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y, reduction="sum").backward()
    if s % 80 == 0: print("calib", s, flush=True)
for h in hs: h.remove()
nrows = len(cal) * T
for t in targets:
    key, k = t["key"], t["k"]
    assert torch.isfinite(H[key]).all() and torch.isfinite(D[key]).all() and D[key].sum() > 0, key
    st(f"{out}/hess/{key}.input.safetensors", {"hessian_upper": H[key].numpy()[np.triu_indices(k)]}, {"k": str(k), "rows": str(nrows)})
    st(f"{out}/hout/{key}.safetensors", {"hout_diag": D[key].numpy()})
for key, r in rows.items():
    x = torch.cat(r); x = x[torch.randperm(len(x), generator=g)[:4096]]
    x.numpy().astype(np.float32).tofile(f"{out}/acts/{key}.f32")
    print("swj rows", key, len(x))

V = model.config.vocab_size
# the teacher as probabilities [N_EVAL, T, V] and sum p log p per position: KL = plogp - p . z + logsumexp(z)
tp = np.lib.format.open_memmap(out + "/prob.npy.part", mode="w+", dtype=np.float32, shape=(N_EVAL, T, V))
plogp = np.zeros((N_EVAL, T))
with torch.no_grad():
    for s in range(0, N_EVAL, BS):
        l = torch.log_softmax(model(input_ids=ev[s:s + BS], use_cache=False).logits, -1)
        tp[s:s + BS] = l.exp().numpy(); plogp[s:s + BS] = (l.exp().double() * l.double()).sum(-1).numpy()
tp.flush(); os.replace(out + "/prob.npy.part", out + "/prob.npy"); np.save(out + "/plogp.npy", plogp)
json.dump({"model": mdir, "tensors": targets, "V": V}, open(out + "/meta.json", "w"), indent=1)
print("done", len(targets), "tensors", sum(t["n"] * t["k"] for t in targets), "weights")
