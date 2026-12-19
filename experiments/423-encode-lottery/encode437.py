#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""encode437.py ARM --seed S [--seed-u U] [--seed-v V] [--layers LO-HI] [--card N] (w437, INDEX #423, box2) -- Qwen3.8-27B trunk encode with ktquant root 3
(c6af85c + the w437 side-seed patch c524026, which is c6af85c bit for bit when KTQ_W437_SEED_U / _V are unset), psp OFF, one exl3v3_tool process a tensor.

Recipe = the ktqar loop's root-3 call (ktqar/bench.py + config/box2-root3.toml) minus `--psp-mode 2`: `tensor --scaled-hessian --sigma <0.005 layer-input
group q/k/v/GDN qkv/z, else 0.025> --hout bn1920 --seed S [--tile-cd 3 on attn q] --block-order auto`, H_in = the challenge calib Hessians, H_out = bn1920
(= the loop's packs' hout files, sha checked), every tensor the same --seed (as the loop and w436).  Rates: the shipped KTQ-V1 2.50 allocation (w214
map214.json, one rate a container; gate / up share it).  No C9, no swj (the tool's output only; identical treatment in every arm).
--seed-u / --seed-v: su (resp. sv) drawn from that seed instead of S (the patch's env vars), for su-only / sv-only swaps.
Output /hero/q27/w437/enc/ARM/<key>/r.k<K>.{record.u32,suh.f16,svh.f16}, tool.jsonl (the tool's proxy_record / proxy_2s line), done (after the files).
Restartable (done markers); ARM/arm.json records the arm's definition (refused if a rerun's definition differs)."""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
from rxq import qwen35                       # noqa: E402  (layer plan / Hessian names / families: ourq's, unchanged)

Q = "/data/q27"; W = f"{Q}/w437"
TOOL = os.environ.get("W437_TOOL", f"{W}/build/tool/exl3v3_tool")
CKPT, HESS, HOUT = f"{Q}/models/qwen38-27b-bf16", f"{Q}/challenge/hessians/calib", f"{Q}/w210/hout/bn1920"
CONT = {"attn_qg": "attn_qg", "attn_k": "attn_k", "attn_v": "attn_v", "attn_output": "attn_output", "ssm_qkv": "ssm_qkv", "ssm_z": "ssm_z", "ssm_out": "ssm_out",
        "ffn_gate": "ffn_gate_up", "ffn_up": "ffn_gate_up", "ffn_down": "ffn_down"}
INPUT_GROUP = ("attn_qg", "attn_k", "attn_v", "ssm_qkv", "ssm_z")


def rate(mp, key):
    return mp[f"blk.{qwen35.layer_of(key)}.{CONT[qwen35.family(key)]}.weight"]["rate"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seed-u", type=int, default=None); ap.add_argument("--seed-v", type=int, default=None)
    ap.add_argument("--layers", default="0-63"); ap.add_argument("--card", default=os.environ.get("CARD", "0"))
    a = ap.parse_args()
    mp = json.load(open(f"{Q}/w214/lv/2.50/map214.json"))["weights"]
    out = f"{W}/enc/{a.arm}"; os.makedirs(out, exist_ok=True)
    spec = {"seed": a.seed, "seed_u": a.seed_u, "seed_v": a.seed_v, "tool": TOOL, "psp": "off", "alloc": "map214 2.50", "hout": HOUT, "hess": HESS}
    sf = f"{out}/arm.json"
    if os.path.exists(sf):
        old = json.load(open(sf)); assert old == spec, f"{a.arm}: arm.json differs from this call: {old} vs {spec}"
    else:
        json.dump(spec, open(sf + ".part", "w"), indent=1); os.replace(sf + ".part", sf)
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=str(a.card), LD_LIBRARY_PATH="/opt/rocm/lib")
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "KTQ_W437_SEED_U", "KTQ_W437_SEED_V"): env.pop(k, None)
    if a.seed_u is not None: env["KTQ_W437_SEED_U"] = str(a.seed_u)
    if a.seed_v is not None: env["KTQ_W437_SEED_V"] = str(a.seed_v)
    lo, hi = map(int, a.layers.split("-")); t0 = time.time(); wl = open(f"{out}/wall.jsonl", "a")
    for l in range(lo, hi + 1):
        for hname, keys in qwen35.layer_plan(l):
            for key in keys:
                fam = qwen35.family(key); K = rate(mp, key); Ks = "%g" % K; d = f"{out}/{key}"
                if os.path.exists(f"{d}/done"): continue
                os.makedirs(d, exist_ok=True)
                cmd = [TOOL, "tensor", "--key", key, "--hname", hname, "--K", Ks, "--ckpt", CKPT, "--hess", HESS, "--hout", HOUT, "--scaled-hessian",
                       "--sigma", "0.005" if fam in INPUT_GROUP else "0.025", "--seed", str(a.seed), "--out", f"{d}/r"] + \
                      (["--tile-cd", "3"] if fam == "attn_qg" else []) + ["--block-order", "auto"]
                t = time.time()
                r = subprocess.run(cmd, env=env, stdout=open(f"{d}/tool.jsonl", "w"), stderr=open(f"{d}/tool.err", "w"))
                ok = r.returncode == 0 and all(os.path.exists(f"{d}/r.k{Ks}.{x}") for x in ("record.u32", "suh.f16", "svh.f16"))
                if not ok:
                    sys.exit(f"{a.arm} {key}: tool rc {r.returncode}: " + open(f"{d}/tool.err").read()[-600:])
                open(f"{d}/done", "w").write("ok\n")
                wl.write(json.dumps({"key": key, "fam": fam, "K": K, "wall": round(time.time() - t, 2)}) + "\n"); wl.flush()
                print(f"{a.arm} {key} K{Ks} {time.time() - t:.1f}s", flush=True)
    print(f"ENCODE {a.arm} layers {a.layers} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
