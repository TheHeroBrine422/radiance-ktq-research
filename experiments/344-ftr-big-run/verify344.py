#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""verify338.py POOL [--chat N] (box2) -- w344: check a recorded w344 multi-turn stratum golden /data/q27/pools344/POOL/golden: counts (docs, rows, tokens, file sizes), finiteness of rows.f32 (3 floats a row) / top.bin (512 x (int32 id, float32 logprob) a row), gen mask (length, 0 / 1,
plain documents all ones, chat documents: scored tokens only inside assistant turns, one scored span per assistant turn), top-512 probability mass, and a printed spot check of N chat documents (first / last scored span text).
Writes /data/q27/pools344/POOL/verify.json and prints a summary. Only reads the golden (no GPU)."""
import json, os, re, sys
import numpy as np
from transformers import AutoTokenizer

pool = sys.argv[1]; nchat = int(sys.argv[sys.argv.index("--chat") + 1]) if "--chat" in sys.argv else 5
G = f"/data/q27/pools344/{pool}/golden"; TKP = "/data/q27/models/qwen38-27b-bf16"
m = json.load(open(f"{G}/kld.json")); docs = m["docs"]; rows = m["rows"]; meta = [json.loads(l) for l in open(f"{G}/corpus.meta.jsonl")]
tk = AutoTokenizer.from_pretrained(TKP); S = tk.convert_tokens_to_ids("<|im_start|>"); E = tk.convert_tokens_to_ids("<|im_end|>"); A = tk.encode("assistant", add_special_tokens=False)[0]
tok = np.memmap(f"{G}/tokens.i32", np.int32, "r"); gen = np.fromfile(f"{G}/gen.u8", np.uint8)
out = {"pool": pool, "docs": len(docs), "rows": rows, "tokens": int(sum(d["tokens"] for d in docs)), "corpus_fnv1a64": m.get("corpus_fnv1a64"), "n_vocab": m["n_vocab"], "top": m["top"]}
sz = {f: os.path.getsize(f"{G}/{f}") for f in ("tokens.i32", "rows.f32", "top.bin", "gen.u8")}
out["sizes_ok"] = sz["tokens.i32"] == 4 * out["tokens"] and sz["rows.f32"] == 12 * rows and sz["top.bin"] == rows * m["top"] * 8 and sz["gen.u8"] == rows
rf = np.fromfile(f"{G}/rows.f32", np.float32).reshape(rows, 3); out["rows_finite"] = bool(np.isfinite(rf).all()); out["rows_col_min"] = rf.min(0).tolist(); out["rows_col_max"] = rf.max(0).tolist(); out["rows_col_mean_all"] = rf.mean(0).tolist()
top = np.memmap(f"{G}/top.bin", np.uint8, "r").reshape(rows, m["top"], 8)
idx = np.linspace(0, rows - 1, 2000).astype(int); t = np.asarray(top[idx]).reshape(-1, 8)
ids = t[:, :4].copy().view(np.int32).ravel(); lp = t[:, 4:].copy().view(np.float32).ravel()
out["top_ids_ok"] = bool(((ids >= 0) & (ids < m["n_vocab"])).all()); out["top_lp_finite"] = bool(np.isfinite(lp).all()); out["top_lp_le0"] = bool((lp <= 1e-4).all())
mass = np.exp(lp.reshape(-1, m["top"])).sum(1); out["top512_mass_mean"] = float(mass.mean()); out["top512_mass_min"] = float(mass.min())
out["gen_values_ok"] = bool(set(np.unique(gen).tolist()) <= {0, 1}); out["gen_rows"] = int(gen.sum())
plain_bad = chat_bad = 0; nchat_docs = nplain = 0; span_mismatch = 0; spot = []; off = 0
for i, d in enumerate(docs):
    t_ = np.asarray(tok[off:off + d["tokens"]]); off += d["tokens"]; g = gen[d["row0"]:d["row0"] + d["tokens"] - 1]       # row j predicts token j + 1
    if not (t_ == S).any():
        nplain += 1; plain_bad += int((g == 0).sum() > 0); continue
    nchat_docs += 1; scored = np.zeros(d["tokens"], np.uint8); scored[1:] = g
    # reference: turns by header
    st = np.where(t_ == S)[0]; n_asst = 0; bad = 0; spans = []
    for k, p in enumerate(st):
        end = st[k + 1] if k + 1 < len(st) else d["tokens"]
        is_a = p + 1 < d["tokens"] and t_[p + 1] == A
        q = p + 1
        while q < d["tokens"] and tk.decode([int(t_[q])]) != "\n": q += 1
        body = slice(q + 1, end)
        if is_a:
            n_asst += 1; spans.append((q + 1, end))
            if scored[q + 1:end].sum() == 0 and end - (q + 1) > 1: bad += 1                 # an assistant turn with nothing scored
        else:
            if scored[p:end].sum() > 0: bad += 1                                           # a non-assistant turn (or its header) scored
        if scored[p:q + 1].sum() > 0: bad += 1                                              # a header scored
    chat_bad += int(bad > 0)
    if len(spot) < nchat and n_asst >= 1 and d["tokens"] > 200:
        a0, a1 = spans[0]; z0, z1 = spans[-1]
        spot.append({"doc": i, "source": meta[i].get("source"), "tokens": d["tokens"], "assistant_turns": n_asst, "scored_tokens": int(scored.sum()), "bad_turns": bad,
                     "first_scored": tk.decode(t_[a0:min(a1, a0 + 25)].tolist()), "last_scored_tail": tk.decode(t_[max(z0, z1 - 12):z1].tolist()),
                     "token_before_first_scored": tk.decode(t_[max(0, a0 - 6):a0].tolist())})
out.update(plain_docs=nplain, plain_docs_with_unscored_rows=plain_bad, chat_docs=nchat_docs, chat_docs_with_mask_problems=chat_bad, spot_check=spot)
json.dump(out, open(f"/data/q27/pools344/{pool}/verify.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "spot_check"}, indent=1))
for s in spot: print(json.dumps(s, ensure_ascii=False))
