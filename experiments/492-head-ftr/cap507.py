#!/usr/bin/env python3
"""cap507.py LEVEL SELECT.json OUT SET [SET ...]  (box2, one card) -- the quantized trunk's final-norm hidden states [bf16] at the scored rows of
w507's documents (select507.py), once, so every training arm runs without the trunk.  w476's cap476.py student path unchanged (the 27B KL
readers' forward: qad323 --eval-only, a8 int8 activations, segments of 1,024 tokens with carried state, whole documents), generalized to two
goldens (calib, tset2).  SET: curve | final | s0 (train rows 0-0.3M) | s1 (0.3-1M) | s2 (1-2M) | s3 (2-3M) in select507's train order.
OUT/<set>.x (bf16 [rows, 5120], documents in order, positions ascending), OUT/<set>.idx.json (per document: gold, doc, kind, golden rows),
OUT/<set>.done (row count) last; OUT/reader-check.json: the reader's own KL on the first 8 documents of the first set."""
import json, os, sys, time
import numpy as np, torch
Q = "/data/q27"; GOLD = {"calib": f"{Q}/challenge/golden/calib", "tset2": "/hero/q27/queue/ext/gold/tset2"}; MODEL = f"{Q}/models/qwen38-27b-bf16"; IN = f"{Q}/w214"
LV, SEL, OUT, *SETS = sys.argv[1:]
S = json.load(open(SEL)); cum = np.cumsum([x["rows"] for x in S["train"]]); B = {"s0": (0, 3e5), "s1": (3e5, 1e6), "s2": (1e6, 2e6), "s3": (2e6, 3e6)}
def entries(s):
    if s in ("curve", "final"): return S[s]
    if s == "slice2": return json.load(open("/hero/q27/w507/code/slice2-s4.json"))["docs"]     # RULE-s4 second slice
    a, b = B[s]; st = cum - np.array([x["rows"] for x in S["train"]]); return [x for x, c in zip(S["train"], st) if a <= c < b]
os.makedirs(OUT, exist_ok=True); C = f"{Q}/w323/code"
if os.environ.get("W507_IN") != "1":
    e = dict(os.environ, W507_IN="1", PYTHONPATH=f"{IN}/pylib-fla", QAD_PIPELINE=f"{Q}/w343/code/tools/pipeline", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6", PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_COMPILE_THREADS="1",
             PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.9,max_split_size_mb:256", MALLOC_MMAP_THRESHOLD_="1048576", MALLOC_TRIM_THRESHOLD_="67108864", PATH=f"{Q}/venv/bin:" + os.environ["PATH"])
    e.pop("CUDA_VISIBLE_DEVICES", None); os.execve(f"{Q}/venv/bin/python", ["python"] + sys.argv, e)
for p in (f"{C}/tools/qad/qad220", f"{C}/tools/qad/qad"): sys.path.insert(0, p)
import qad220 as Z
sys.argv = [f"{C}/experiments/323-break-queue/qad323.py", OUT, "--model", MODEL, "--level", f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", GOLD["calib"], "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask",
            "--head", f"{LV}/head", "--head-perm", f"{LV}/R16.npy", "--ab", f"{LV}/ab.safetensors", "--build-lock", f"{Q}/locks/trainbuild.lock", "--monitor", "0", "--compile-scales", "--compile-ew", "--a8-int8", "--snap-at", "none", "--Q", "1024",
            "--eval-only", "sets", "--eval-sets", f"w507={GOLD['calib']}@/dev/null"]
def grab(a, d, log):
    with torch.no_grad():
        dev = f"cuda:{d.local}"; torch.cuda.set_device(dev); stu = Z.build_student(a, dev, lambda s: log(s, True)); Z.apply196(a, stu, log); Z.ATTN_GQA[0] = a.attn_gqa; Z.apply_remap(a, stu, log); Z.use_seg_attention(stu)
        if a.compile_scales: Z.use_compiled_scales(stu, a.a8, a.a8_int8, a.dynamo_limit)
        elif a.a8: Z.use_a8(stu, a.a8_int8)
        t0 = time.time(); G = {k: Z.D.Gold(v) for k, v in GOLD.items()}; GL = list(G); check = []
        for s in SETS:
            if os.path.exists(f"{OUT}/{s}.done"): continue
            E = entries(s); X = []; idx = []
            for k, x in enumerate(E):
                g = G[x["gold"]]; n = g.ntok(x["doc"]); P, Rw = g.scored(x["doc"], 0, n); assert len(P) == x["rows"], (x, len(P))
                if k < 8 and s == SETS[0] and not os.path.exists(f"{OUT}/reader-check.json"):
                    q0 = None; pp = 0; kl = 0.0
                    while pp < n: qq = min(n, pp + a.Q); v, m, q0 = Z.seg_loss(stu, [g], (0, x["doc"]), pp, qq, q0); kl += float(v); pp = qq
                    check.append({"set": s, "gold": x["gold"], "doc": x["doc"], "kl_sum": kl, "rows": x["rows"]}); del q0
                p, prev = 0, None
                while p < n:
                    q = min(n, p + a.Q); h, prev = Z.run_segment(stu, g.ids(x["doc"], p, q), p, prev); j = P[(P >= p) & (P < q)]
                    if len(j): X.append(h[torch.from_numpy(j - p).to(h.device)].to(torch.bfloat16).cpu())
                    p = q
                del prev; idx.append(dict(gold=x["gold"], doc=x["doc"], kind=x["kind"], rows=Rw.tolist()))
                if k % 40 == 0: log(f"w507 {s} doc {k + 1} / {len(E)} {time.time() - t0:.0f} s")
            Xt = torch.cat(X).contiguous(); nr = sum(len(i["rows"]) for i in idx); assert Xt.shape == (nr, 5120), (Xt.shape, nr)
            Xt.view(torch.int16).numpy().tofile(f"{OUT}/{s}.x.part"); os.replace(f"{OUT}/{s}.x.part", f"{OUT}/{s}.x")
            json.dump(idx, open(f"{OUT}/{s}.idx.json.part", "w")); os.replace(f"{OUT}/{s}.idx.json.part", f"{OUT}/{s}.idx.json"); open(f"{OUT}/{s}.done", "w").write(str(nr)); print("SAVED", s, nr, f"{time.time() - t0:.0f} s", flush=True)
            if check: json.dump(check, open(f"{OUT}/reader-check.json", "w")); check = []
            del X, Xt
        print("CAPTURE DONE", flush=True)
src = open(sys.argv[0]).read()
g = {"__name__": "w507", "__file__": sys.argv[0]}; sys.path.insert(0, os.path.dirname(sys.argv[0])); exec(compile(src, sys.argv[0], "exec"), g)
g["Q"].eval_only = grab; g["Q"].main()
