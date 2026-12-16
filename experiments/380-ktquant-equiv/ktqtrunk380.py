#!/usr/bin/env python3
"""ktqtrunk380.py OUTDIR CARD [--seed-offset 1] [--layers 0-63] -- the shipped 2.50 trunk allocation (w214 map214.json: one rate a container; gate / up share it) encoded with
ktquant's exl3v3_tool, one tensor a process (as our queue jobs): the same Hessians (challenge calib), H_out (bn1920), settings = v3.toml's equivalents
(scaled Hessian, sigma 0.005 on the layer-input group q/k/v / GDN qkv/z else 0.025, sigma_out 0.01, tile CD 3 on attn q_proj only, measured drift, clamp, refit),
with our encoder's sign draws (gensigns380.py all, the KTQ_SIGNS_DIR patch) so that nothing but the encoder differs.
Output OUTDIR/<key>/r.k<K>.{record.u32,suh.f16,svh.f16}, tool.jsonl, wall.txt; restartable (done marker after the files). Per-tensor wall -> OUTDIR/wall.jsonl."""
import json, os, subprocess, sys, time
sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
from rxq import qwen35
out, card = sys.argv[1], sys.argv[2]
so = int(sys.argv[sys.argv.index("--seed-offset") + 1]) if "--seed-offset" in sys.argv else 1
lo, hi = map(int, (sys.argv[sys.argv.index("--layers") + 1] if "--layers" in sys.argv else "0-63").split("-"))
tool = os.environ.get("KTQ_TOOL", "/data/q27/w380/build/tool-signs/exl3v3_tool")
signs = os.environ.get("KTQ_SIGNS", "/data/q27/w380/signs-s%d" % so)
mp = json.load(open("/data/q27/w214/lv/2.50/map214.json"))["weights"]
CONT = {"attn_qg": "attn_qg", "attn_k": "attn_k", "attn_v": "attn_v", "attn_output": "attn_output", "ssm_qkv": "ssm_qkv", "ssm_z": "ssm_z", "ssm_out": "ssm_out",
        "ffn_gate": "ffn_gate_up", "ffn_up": "ffn_gate_up", "ffn_down": "ffn_down"}
env = dict(os.environ, ROCR_VISIBLE_DEVICES=card, LD_LIBRARY_PATH="/opt/rocm/lib")
env.pop("HIP_VISIBLE_DEVICES", None)
os.makedirs(out, exist_ok=True); wl = open(f"{out}/wall.jsonl", "a"); T0 = time.time()
for l in range(lo, hi + 1):
    for hname, keys in qwen35.layer_plan(l):
        for key in keys:
            fam = qwen35.family(key); K = mp[f"blk.{l}.{CONT[fam]}.weight"]["rate"]; Ks = "%g" % K
            d = f"{out}/{key}"
            if os.path.exists(f"{d}/done"): continue
            os.makedirs(d, exist_ok=True)
            sig = "0.005" if fam in ("attn_qg", "attn_k", "attn_v", "ssm_qkv", "ssm_z") else "0.025"
            cmd = [tool, "tensor", "--key", key, "--hname", hname, "--K", Ks, "--ckpt", "/data/q27/models/qwen38-27b-bf16", "--hess", "/data/q27/challenge/hessians/calib",
                   "--hout", "/data/q27/w210/hout/bn1920", "--scaled-hessian", "--sigma", sig, "--seed", "0", "--out", f"{d}/r"] + (["--tile-cd", "3"] if fam == "attn_qg" else [])
            e2 = dict(env, KTQ_SIGNS_DIR=f"{signs}/{key}")
            t = time.time()
            r = subprocess.run(cmd, env=e2, stdout=open(f"{d}/tool.jsonl", "w"), stderr=open(f"{d}/tool.err", "w"))
            w = time.time() - t
            assert r.returncode == 0 and all(os.path.exists(f"{d}/r.k{Ks}.{x}") for x in ("record.u32", "suh.f16", "svh.f16")), f"tool failed: {key}"
            sec = None
            for ln in open(f"{d}/tool.jsonl"):
                j = json.loads(ln)
                if "sec" in j: sec = j["sec"]
            open(f"{d}/done", "w").write("ok\n")
            wl.write(json.dumps({"key": key, "fam": fam, "K": K, "wall": round(w, 3), "sec": sec}) + "\n"); wl.flush()
            print(f"{key} K{Ks} {w:.1f}s", flush=True)
print("TRUNK DONE wall", round(time.time() - T0, 1), flush=True)
