#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""judge475.py SPEC.json (box2, one card; w475, INDEX #461): the judge reads of AUTO's coarse stage on the 27B with radiance (int8 activations, bf16 KV, corrected mask).
SPEC: {auto (level + .json), arms: {name: scales file}, container, codes, base, slices, reads, work, card_log, gate_pct, limit_min}.  Order: r13g05 and auto on JUDGE + TOOLS, then root on JUDGE if the card time allows it.
Nothing is read when AUTO stopped early or its held-back typical gain is smaller than gate_pct: <reads>/VERDICT-GATE.json says why.  A read that exists is not made again.
An arm = suh / svh planes + the norm planes (an overlay's, else the checkpoint's from the untouched container `base`) written into our own container copy.  -> <reads>/<arm>.<slice>.npz (kl, top1, doc of the scored rows)."""
import fcntl, json, os, sys, time

S = json.load(open(sys.argv[1])); T0 = time.time(); R_ = S["reads"]; os.makedirs(R_, exist_ok=True); os.environ["KL_DIR"] = S["radkl"] + "/kl"; sys.path[:0] = [S["radkl"], S["radkl"] + "/kl"]
import numpy as np
from ktquant_kl import golden, rad as R, readers


def st(path):
    import struct
    with open(path, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); b = f.read()
    h.pop("__metadata__", None); return {k: (v["dtype"], v["shape"], b[slice(*v["data_offsets"])]) for k, v in h.items()}


def rad_norm(n):
    if n == "model.language_model.norm.weight": return "output_norm.weight"
    l, s = n[len("model.language_model.layers."):].split(".", 1); return f"blk.{l}." + {"input_layernorm.weight": "attn_norm", "post_attention_layernorm.weight": "ffn_norm"}[s] + ".weight"


def patch(r, base, scales, overlay):
    s = st(scales); todo = []; units = [n for n in r.entries if n.startswith("blk.") and n.split(".")[2] in R.FAM and int(n.split(".")[1]) < 64]; assert len(units) == 336
    def get(name, n): d, sh, b = s.pop(name); x = np.frombuffer(b, "<f2"); assert d == "F16" and sh == [n] and np.isfinite(x).all() and (x != 0).all(), name; return b
    for u in units:
        _, blk, fam, _ = u.split("."); ks = [f"model.language_model.layers.{blk}.{x}" for x in R.FAM[fam]]; rows, cols = r.entries[u].shape; pl = r.entries[u].planes
        todo += [(pl["suh"], get(ks[0] + ".suh", cols)), (pl["svh"], b"".join(get(k + ".svh", rows // len(ks)) for k in ks))] + ([(pl["suh.1"], get(ks[1] + ".suh", cols))] if len(ks) == 2 else [])
    assert not s, sorted(s)[:3]; ov = {rad_norm(k): v for k, v in (st(overlay) if overlay else {}).items()}; norms = [n for n in r.entries if n == "output_norm.weight" or (n.startswith("blk.") and int(n.split(".")[1]) < 64 and n.split(".")[2] in ("attn_norm", "ffn_norm"))]; assert len(norms) == 129 and set(ov) <= set(norms)
    for n in norms:
        ref = base.read(n, "codes"); b = ov[n][2] if n in ov else ref; assert len(b) == len(ref) == 10240 and (n not in ov or ov[n][0] == "BF16"); todo.append((r.entries[n].planes["codes"], b))
    with open(r.path, "r+b") as f:
        for (o, n), b in todo: assert len(b) == n; f.seek(o); f.write(b)
    return len(ov)


def out(p, o):
    with open(p + ".part", "w") as f: json.dump(o, f)
    os.replace(p + ".part", p)


A = json.load(open(S["auto"] + ".json")) if os.path.exists(S["auto"] + ".json") else None; gate = {"held_back_typical_pct": A and A["typical_pct"], "needed": -S["gate_pct"]}
if not A or A["typical_pct"] > -S["gate_pct"]: out(R_ + "/VERDICT-GATE.json", {**gate, "read": False, "why": "AUTO stopped early" if not A else "held-back typical gain too small"}); print("no judge read:", gate); sys.exit(0)
lock = open(S["container"] + ".lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX); r, base = R.Rad(S["container"]), R.Rad(S["base"]); G = {n: golden.Golden(f"{S['slices']}/{n}") for n in ("JUDGE", "TOOLS")}; SL = {n: golden.Slice(g) for n, g in G.items()}
readers.target_sha = lambda p: "root codes " + S["codes"][:16]
for n, s in SL.items(): s.describe = lambda n=n: {"golden": f"{S['slices']}/{n}", "manifest_sha256": G[n].manifest_sha}
rd = readers.RadianceReader(S["bin"], home=S["home"], kv="bf16", max_seqs=8, work=S["work"], timeout=1500, log=lambda *x: None, settings=["memory.host-headroom-mib=8192", "num-speculative-tokens=0"]); old = sum(json.loads(l)["seconds"] for l in open(S["card_log"])); info = {}
for arm, sets in (("r13g05", ["JUDGE", "TOOLS"]), ("auto", ["JUDGE", "TOOLS"]), ("root", ["JUDGE"])):
    if all(os.path.exists(f"{R_}/{arm}.{n}.npz") for n in sets): continue
    used = (old + time.time() - T0) / 60
    if arm == "root" and used > S["limit_min"] - 8: print(f"root is not read: {used:.0f} card-min used"); info["root_skipped"] = used; break
    t = time.time(); d = S["auto"]; no = patch(r, base, d + "/scales.safetensors" if arm == "auto" else S["arms"][arm], d + "/overlay.safetensors" if arm == "auto" else None); X = rd.read(S["container"], [SL[n] for n in sets]); raw = np.fromfile(S["work"] + "/report.json.rows", np.float32).reshape(-1, 4); a = 0
    for n, x in zip(sets, X):
        g = G[n]; q = raw[a:a + g.n_rows]; a += g.n_rows; m = np.concatenate(SL[n].masks); doc = np.concatenate([np.full(int(k.sum()), i, np.int32) for i, k in enumerate(SL[n].masks)]); kl = q[m, 0]; assert np.allclose(np.bincount(doc, kl.astype(np.float64), len(g.docs)), [e["kl_sum"] for e in x["docs"]], rtol=1e-5); p = f"{R_}/{arm}.{n}.npz"; np.savez(p + ".part.npz", kl=kl, top1=q[m, 3] > 0.5, doc=doc); os.replace(p + ".part.npz", p); print(arm, n, f"KL {x['kl_row']:.6f}", len(kl), "rows", f"top-1 {q[m, 3].mean():.4f}, column 3 values {np.unique(q[:200000, 3])[:4]}", flush=True)
    assert a == len(raw); print(arm, no, "norm planes,", round(time.time() - t), "s", X[0]["timing"], flush=True)
out(R_ + "/VERDICT-GATE.json", {**gate, "read": True, **info, "judge_seconds": round(time.time() - T0)})
with open(S["card_log"], "a") as f: f.write(json.dumps({"stage": "judge", "rc": 0, "seconds": round(time.time() - T0, 1)}) + "\n")
