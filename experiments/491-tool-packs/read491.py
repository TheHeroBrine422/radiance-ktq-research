#!/usr/bin/env python3
"""read491.py ARM [own] (box2, card held by the caller, card = CARD): w460's t4read.py load path through pos491_inner.py, over klF + kl460T -> reads/<ARM>, or with "own" over
w230's model-written turns (own-tools.json / own-agent.json: golden document indices) -> reads-own/<ARM>; each gets eval-*.json and pos.npz."""
import os, subprocess, sys, time
Q = "/data/q27"; IN = f"{Q}/w214"; LV = f"{IN}/lv/2.50"; T = "/hero/q27/w506"; W = "/hero/q27/w460/w27"; CAL = f"{Q}/challenge/golden/calib"
SETS = {"klF": f"{CAL}@{W}/slices/kl438F.json", "klT": f"{CAL}@{W}/slices/kl460T.json"}
arm, card = sys.argv[1], os.environ["CARD"]; own = sys.argv[2:] == ["own"]; out = f"{T}/reads{'-own' if own else ''}/{arm}"
if own: SETS = {n: f"/hero/q27/queue/ext/gold/{g}@{T}/own-{n}.json" for n, g in (("tools", "tset2"), ("agent", "tset1"))}; level = f"{T}/arms{'-own' if own else ''}/{arm}/trunk"; os.makedirs(out, exist_ok=True)
assert os.path.exists(f"{level}/q-L63.safetensors"), level
cmd = [f"{Q}/venv/bin/python", f"{T}/pos491_inner.py", out, "--model", f"{Q}/models/qwen38-27b-bf16", "--level", level,
       "--chunks", f"@{IN}/chunks214.txt", "--calib", CAL, "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask",
       "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0",
       "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", "none", "--Q", "1024", "--eval-only", "sets", "--eval-sets", ",".join(f"{n}={v}" for n, v in SETS.items())]
env = dict(os.environ, PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{Q}/w343/code/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6", ROCR_VISIBLE_DEVICES=card,
           PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1", PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256",
           MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864", PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
env.pop("HIP_VISIBLE_DEVICES", None); env.pop("CUDA_VISIBLE_DEVICES", None)
t0 = time.time()
rc = subprocess.run(cmd, env=env, stdout=open(f"{out}/stdout.log", "a"), stderr=subprocess.STDOUT).returncode
open(f"{T}/seconds.txt", "a").write(f"{arm} {time.time() - t0:.0f} rc {rc}\n")
ok = rc == 0 and os.path.exists(f"{out}/pos.npz") and all(os.path.exists(f"{out}/eval-{n}.json") for n in SETS)
print(f"READ {arm} {'DONE' if ok else 'FAILED'} rc {rc} {time.time() - t0:.0f}s", flush=True)
sys.exit(0 if ok else 1)
