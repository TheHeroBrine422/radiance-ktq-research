#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""hin340.py --card N (w340, critic E3 + E9-diag) -- input statistics of a few linears over two calib document groups, from the bf16 model (rxq.forward's staged
forward = rxq.hin's: transformers' Qwen3_5DecoderLayer, use_cache False, each window prefilled alone, positions from 0), layers 0..44 only.

Groups (docs.json, written by this script once, from calib's kld.json / gen.u8 and pools-v3.json; the first 8,192 tokens of a document = the FTR row cap):
  fit  = calib fit-pool documents in index order until >= 100k tokens (E3's "0.1M fit rows"; also H_fit, E9's training-side reference);
  chat = 50 calib multi-turn chats (>= 3 scored assistant turns in gen.u8) from the fit / search / qad pools, never verify: every wildchat one (27 qualify), then
         smoltalk2/everyday / multi-turn-reasoning in index order (23, all multi-turn-reasoning) (E9's H_chat). LC (xcorp) and F2 (xgap) documents are not calib documents.
Per group and linear input: S = sum x x^T (fp32 addmm per 4096 rows, as rxq.hin), s = sum x, n = tokens -> OUT/<group>/<name>.pt {"H": S / n (fp32), "mu": s / n (fp64), "n"}.
Inputs: L12 out_proj (out12), L12 down_proj (down12), L43 o_proj (o43), L44 out_proj (out44), L44 gate/up (post_attention.input: up44), L44 down_proj (down44).
Also OUT/werr-<tag>.pt: the shipped 2.50 dequantized weight minus the bf16 original (E9's code-error X) for out44 / down44 / up44.
OUT = /data/q27/w340/e39. Restartable at the group level (finished groups' files are kept; a killed run redoes the forward)."""
import argparse, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--card", default=os.environ.get("CARD", "0")); ap.add_argument("--fit-tokens", type=int, default=100_000)
ap.add_argument("--n-chat", type=int, default=50); ap.add_argument("--cap", type=int, default=8192); ap.add_argument("--stage", type=int, default=9)
a = ap.parse_args()
Q = "/data/q27"; MODEL = f"{Q}/models/qwen38-27b-bf16"; CAL = f"{Q}/challenge/golden/calib"; OUT = f"{Q}/w340/e39"; SHIP = f"{Q}/w214/lv/2.50/trunk"
sys.path.insert(0, f"{Q}/w323/code/tools/pipeline")
from rxq import forward as F  # noqa: E402
import torch  # noqa: E402

LP = "model.language_model.layers"
TAPS = {"out12": (12, "linear_attn.out_proj"), "down12": (12, "mlp.down_proj"), "o43": (43, "self_attn.o_proj"), "out44": (44, "linear_attn.out_proj"),
        "up44": (44, "mlp.gate_proj"), "down44": (44, "mlp.down_proj")}
WERR = {"out44": f"{LP}.44.linear_attn.out_proj", "down44": f"{LP}.44.mlp.down_proj", "up44": f"{LP}.44.mlp.up_proj"}
GROUPS = ("fit", "chat")


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


def pick_docs():
    p = f"{OUT}/docs.json"
    if os.path.exists(p): return json.load(open(p))
    m = json.load(open(f"{CAL}/kld.json"))["docs"]; g = np.fromfile(f"{CAL}/gen.u8", np.uint8); pool = json.load(open(f"{OUT}/pools-v3.json"))["pool"]
    fit, n = [], 0
    for i, d in enumerate(m):
        if pool[i] != "fit": continue
        fit.append(i); n += min(d["tokens"], a.cap)
        if n >= a.fit_tokens: break

    def turns(i):
        d = m[i]; x = g[d["row0"]:d["row0"] + d["tokens"] - 1].astype(np.int8)
        return int(((x[1:] == 1) & (x[:-1] == 0)).sum() + (len(x) > 0 and x[0] == 1))
    ok = [i for i, d in enumerate(m) if pool[i] in ("fit", "search", "qad") and turns(i) >= 3]
    wc = [i for i in ok if m[i]["source"] == "wildchat"]
    st = [i for i in ok if m[i]["source"] in ("smoltalk2/everyday", "smoltalk2/multi-turn-reasoning")]
    chat = (wc + st)[:a.n_chat]
    r = {"fit": fit, "chat": chat, "turns": {str(i): turns(i) for i in chat}, "sources": {str(i): m[i]["source"] for i in fit + chat},
         "pools": {str(i): pool[i] for i in fit + chat}, "cap": a.cap, "rule": __doc__.split("Groups")[1].split("Per group")[0].strip()}
    json.dump(r, open(p, "w"), indent=1); return r


def main():
    os.makedirs(OUT, exist_ok=True); docs = pick_docs()
    todo = [gr for gr in GROUPS if not all(os.path.exists(f"{OUT}/{gr}/{t}.pt") for t in TAPS)]
    torch.set_grad_enabled(False); dev = "cuda"
    if todo:
        m = json.load(open(f"{CAL}/kld.json"))["docs"]; toff = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])])
        toks = np.memmap(f"{CAL}/tokens.i32", np.int32, "r")
        M = F.Model(MODEL, dev); M.make_rotary(); emb = M.embed_memmap(); H = M.H
        units = [(gr, i, min(m[i]["tokens"], a.cap)) for gr in todo for i in docs[gr]]
        log(f"groups {todo}: {len(units)} windows, {sum(u[2] for u in units)} tokens")
        hid = [None] * len(units)
        acc = {(gr, t): None for gr in todo for t in TAPS}
        cur = {"gr": None}

        def hook(t):
            def f(mod, args):
                x = args[0].reshape(-1, args[0].shape[-1]); key = (cur["gr"], t)
                if acc[key] is None: acc[key] = [torch.zeros(x.shape[1], x.shape[1], device=dev), torch.zeros(x.shape[1], dtype=torch.float64, device=dev), 0]
                A = acc[key]
                for r in range(0, x.shape[0], 4096):
                    xb = x[r:r + 4096].float(); A[0].addmm_(xb.T, xb); A[1] += xb.sum(0).double()
                A[2] += x.shape[0]
            return f
        last = max(l for l, _ in TAPS.values()) + 1
        for lo in range(0, last, a.stage):
            hi = min(last, lo + a.stage); t0 = time.time(); mods = M.load_layers(lo, hi); hooks = []
            for i, ly in mods:
                for t, (l, mp) in TAPS.items():
                    if l == i: hooks.append(ly.get_submodule(mp).register_forward_pre_hook(hook(t)))
            for j, (gr, i, n) in enumerate(units):
                cur["gr"] = gr
                if lo == 0: x = torch.from_numpy(emb[np.asarray(toks[toff[i]:toff[i] + n], np.int64)]).view(torch.bfloat16)[None].to(dev)
                else: x = hid[j].to(dev)
                x = M.run_layers(mods, x, cache=False); hid[j] = x.cpu(); del x
            for h in hooks: h.remove()
            del mods; torch.cuda.empty_cache(); log(f"layers {lo}..{hi - 1}: {time.time() - t0:.0f} s")
        for (gr, t), A in acc.items():
            os.makedirs(f"{OUT}/{gr}", exist_ok=True)
            torch.save({"H": (A[0].double() / A[2]).float().cpu(), "mu": (A[1] / A[2]).cpu(), "n": A[2], "tap": TAPS[t]}, f"{OUT}/{gr}/{t}.pt.part")
            os.replace(f"{OUT}/{gr}/{t}.pt.part", f"{OUT}/{gr}/{t}.pt"); log("saved", gr, t, A[2])
        del hid, acc; torch.cuda.empty_cache()
    from rxq import deq
    from safetensors import safe_open
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]; lv = deq.Level(SHIP, dev)
    for t, key in WERR.items():
        if os.path.exists(f"{OUT}/werr-{t}.pt"): continue
        with safe_open(f"{MODEL}/{idx[key + '.weight']}", "pt") as f: w = f.get_tensor(key + ".weight").float().to(dev)
        e = (lv.get(key).float() - w).cpu(); torch.save({"E": e, "key": key}, f"{OUT}/werr-{t}.pt.part"); os.replace(f"{OUT}/werr-{t}.pt.part", f"{OUT}/werr-{t}.pt")
        log("werr", t, float(e.norm() / w.norm().cpu()))
    open(f"{OUT}/HIN.done", "w").close(); log("HIN340 DONE")


if __name__ == "__main__":
    main()
