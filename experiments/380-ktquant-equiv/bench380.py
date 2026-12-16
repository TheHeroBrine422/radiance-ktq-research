#!/usr/bin/env python3
"""bench380.py -- the w380 encoder benchmark: a fixed set of 13 27B linears x K {shipped, 2, 3.375, 4} (bench-set.json), encoded by a variant, scored with ONE
encoder-independent metric set from the decoded records, compared with data/w380/baseline.json.   Run on box2 (bench.sh wraps env / card lock).

  bench380.py run   VARIANT [--label L] [--tags a,b] [--ks 2,4] [--rxq-args "--set quant.x=y ..."] [--ref ours-prod] [--card 0]   encode + score + compare
  bench380.py score DIR KIND VARIANT [--tags ..] [--ks ..]       score existing records (KIND rxq: DIR/K<K>/t-<key>.safetensors + log.jsonl; ktq: DIR/<tag>/r.k<K>.* + tool.jsonl)
  bench380.py baseline OUT.json                                   (re)build baseline.json from the w380 runs under /data/q27/w380 (ours/prod, ours/noblk, ktq/signs, ktq/own)
VARIANT: rxq (our production recipe: rxq quant, v3.toml, seed offset 0, profiler on as in the queue; --rxq-args adds settings, e.g. --set quant.block_order.enable=false),
         ktq (ktquant exl3v3_tool, our torch sign draws via the KTQ_SIGNS_DIR patch), ktq-own (ktquant, its splitmix64 signs).

Metrics (all from the decoded stored record = f16 suh / svh as stored, BEFORE C9 / swj; E = W - Wq in the original basis (out n, in k); H = the undamped calib H_in (the
challenge's sum x x^T, scale cancels); h = the bn1920 H_out diagonal (hout_diag, raw); e_n = E_n H E_n^T, r_n = W_n H W_n^T per output row n):
  proxy_hin = sum_n e_n / sum_n r_n                      = tr(E H E^T) / tr(W H W^T)                     (H_in only)
  proxy_2s  = sum_n h_n e_n / sum_n h_n r_n              = tr(E H E^T diag(h)) / tr(W H W^T diag(h))     (H_in (x) H_out, diagonal H_out)
  rel_err   = ||E||_F / ||W||_F                           (relative weight error)
  encode_s  = rxq: the job's per-tensor wall (stage profiler on, no save_wq); ktq: the tool's 'quantize' seconds (+ load_s: its Hessian / weight read, shared by the Ks of a run)
Comparison: per (tag, K) the ratio of the run's metric to the baseline variant's (lower is better; time: lower is faster), geometric mean over all pairs and per family."""
import json, math, os, subprocess, sys, time, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__))
W = "/data/q27/w380"
REPO_DATA = os.path.join(HERE, "..", "..", "data", "w380")
BASE = os.environ.get("W380_BASELINE", os.path.join(REPO_DATA, "baseline.json") if os.path.exists(os.path.join(REPO_DATA, "baseline.json")) else f"{W}/baseline.json")
BSET = os.environ.get("W380_BENCHSET", os.path.join(REPO_DATA, "bench-set.json") if os.path.exists(os.path.join(REPO_DATA, "bench-set.json")) else f"{W}/bench-set.json")
CK, HESS, HOUT = "/data/q27/models/qwen38-27b-bf16", "/data/q27/challenge/hessians/calib", "/data/q27/w210/hout/bn1920"
# w381: another box (dad1) runs the set from a pack (experiments/381-ktquant-117/mkpack381.py): W380_CK / W380_HESS / W380_HOUT / W380_SIGNS / W380_PIPE (the rxq tree)
CK, HESS, HOUT = os.environ.get("W380_CK", CK), os.environ.get("W380_HESS", HESS), os.environ.get("W380_HOUT", HOUT)
SIGNS = os.environ.get("W380_SIGNS", f"{W}/signs")
PIPE = os.environ.get("W380_PIPE", os.path.join(W, "code/tools/pipeline"))
FAM = lambda key: __import__("rxq.qwen35", fromlist=["x"]).family(key)


def load_set(tags=None, ks=None):
    bs = json.load(open(BSET)); out = []
    for t in bs["tensors"]:
        if tags and t["tag"] not in tags: continue
        for K in t["K"]:
            if ks and K not in ks: continue
            out.append((t, K))
    return bs, out


def kn(K): return "%g" % K


def score_one(dev, key, hname, K, tr, suh, svh, cache):
    """decode + the three metrics. tr int16 [kt, nt, 16K] cpu, suh / svh f16 cpu"""
    import torch
    from safetensors import safe_open
    from rxq import deq, quant, config as C
    if "table" not in cache:
        cache["table"] = torch.from_numpy(deq.lut("mad", C.mad_params(C.load(None)))).to(dev)
    if cache.get("hname") != hname:
        cache.pop("H", None); torch.cuda.empty_cache()
        cache["H"] = quant.hessian(f"{HESS}/{hname}.safetensors", hname, dev)["H"]; cache["hname"] = hname
    H = cache["H"]
    Wq = deq.weight(tr.to(dev), suh.to(dev), svh.to(dev), float(K), cache["table"]).T.contiguous()      # (out, in) f32
    ck = cache.setdefault("ck", quant.Ckpt(CK)); w = ck.get(key + ".weight").to(dev).float()
    with safe_open(f"{HOUT}/{key}.safetensors", "pt", device="cpu") as f: h = f.get_tensor("hout_diag").float().to(dev)
    e = torch.zeros(w.shape[0], dtype=torch.float64, device=dev); r = torch.zeros_like(e)
    for a in range(0, w.shape[0], 2048):
        E = w[a:a + 2048] - Wq[a:a + 2048]; W_ = w[a:a + 2048]
        e[a:a + 2048] = ((E @ H) * E).sum(1).double(); r[a:a + 2048] = ((W_ @ H) * W_).sum(1).double()
    rel = float(((w - Wq).double().square().sum() / w.double().square().sum()).sqrt())
    out = {"proxy_hin": float(e.sum() / r.sum()), "proxy_2s": float((h.double() * e).sum() / (h.double() * r).sum()), "rel_err": rel}
    del Wq, w, e, r; return out


def read_rxq(d, key, K):
    import numpy as np, torch
    from safetensors import safe_open
    tf = f"{d}/K{kn(K)}/t-{key}.safetensors"
    if not os.path.exists(tf): return None
    with safe_open(tf, "pt") as f: tr, su, sv = f.get_tensor(key + ".trellis"), f.get_tensor(key + ".suh"), f.get_tensor(key + ".svh")
    rec = next((json.loads(l) for l in open(f"{d}/K{kn(K)}/log.jsonl") if json.loads(l)["key"] == key), None)
    st = (rec or {}).get("rxq", {}).get("stages") or {}
    wall = (rec or {}).get("rxq", {}).get("wall")
    t = {"encode_s": None if wall is None else round(wall - st.get("save_wq", 0.0), 3), "profiled": bool(st)}
    return tr, su, sv, t


def read_ktq(d, tag, K):
    import numpy as np, torch
    pre = f"{d}/{tag}/r.k{kn(K)}"
    if not os.path.exists(pre + ".record.u32"): return None
    su = torch.from_numpy(np.fromfile(pre + ".suh.f16", dtype=np.uint16).view(np.int16).copy()).view(torch.float16)
    sv = torch.from_numpy(np.fromfile(pre + ".svh.f16", dtype=np.uint16).view(np.int16).copy()).view(torch.float16)
    rec = np.fromfile(pre + ".record.u32", dtype=np.uint32); nt, kt, nw = sv.numel() // 16, su.numel() // 16, int(round(8 * K))
    tr = torch.from_numpy(np.ascontiguousarray(rec.reshape(nt, kt, nw).transpose(1, 0, 2)).view(np.int16).reshape(kt, nt, 2 * nw))
    t = {}
    for l in open(f"{d}/{tag}/tool.jsonl"):
        j = json.loads(l)
        if "sec" in j and kn(float(j["K"])) == kn(K): t = {"encode_s": j["sec"]["quantize"], "load_s": j["sec"]["load"], "profiled": False}
    return tr, su, sv, t


def score(d, kind, variant, tags=None, ks=None):
    import torch
    sys.path.insert(0, PIPE)
    dev = torch.device("cuda", 0); cache = {}; res = {}
    bs, todo = load_set(tags, ks)
    for t, K in todo:
        got = read_rxq(d, t["key"], K) if kind == "rxq" else read_ktq(d, t["tag"], K)
        if got is None: continue
        tr, su, sv, tm = got
        m = score_one(dev, t["key"], t["hname"], K, tr, su, sv, cache); m.update(tm)
        res[f"{t['tag']}|{kn(K)}"] = m
        print(f"{variant:12s} {t['tag']:8s} K{kn(K):6s} hin {m['proxy_hin']:.4e}  2s {m['proxy_2s']:.4e}  rel {m['rel_err']:.4e}  enc {m.get('encode_s')}", flush=True)
    return res


def compare(res, variant, ref):
    if not os.path.exists(BASE): print("no baseline.json"); return
    base = json.load(open(BASE))["entries"].get(ref)
    if base is None: print(f"baseline has no {ref}"); return
    bs = json.load(open(BSET)); fam = {t["tag"]: t["family"] for t in bs["tensors"]}
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    print(f"\n{variant} vs baseline {ref}  (ratio of the run's metric to the baseline's, lower = better; time lower = faster)")
    print(f"{'tag':8s} {'K':>6s} {'proxy_hin':>10s} {'proxy_2s':>10s} {'rel_err':>10s} {'encode_s':>10s}")
    for k, m in res.items():
        b = base.get(k)
        if not b: continue
        tag, K = k.split("|"); r = {x: m[x] / b[x] if b.get(x) and m.get(x) else None for x in ("proxy_hin", "proxy_2s", "rel_err", "encode_s")}
        print(f"{tag:8s} {K:>6s} " + " ".join(f"{r[x]:10.4f}" if r[x] else f"{'-':>10s}" for x in ("proxy_hin", "proxy_2s", "rel_err", "encode_s")))
        for x, v in r.items():
            if v: rows["all"][x].append(v); rows[fam[tag]][x].append(v)
    print("geometric mean ratio:")
    for f, d in rows.items(): print(f"  {f:12s} n={len(d['proxy_hin']):3d}  " + "  ".join(f"{x} {math.exp(sum(map(math.log, v)) / len(v)):.4f}" for x, v in d.items()))


def encode(variant, label, tags, ks, rxq_args, card):
    bs, todo = load_set(tags, ks); out = f"{os.environ.get('W380_BENCHDIR', W + '/bench')}/{label}"; os.makedirs(out, exist_ok=True)
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=str(card)); env.pop("HIP_VISIBLE_DEVICES", None)
    byt = collections.OrderedDict()
    for t, K in todo: byt.setdefault(t["tag"], (t, []))[1].append(K)
    for tag, (t, Ks) in byt.items():
        if variant == "rxq":
            cmd = [sys.executable, "-m", "rxq", "quant", "--keys", t["key"], "-K", ",".join(kn(K) for K in Ks), "--ckpt", CK, "--hess", HESS, "--hout", HOUT,
                   "-o", out + "/K{K}", "--device", "0", "--seed-offset", "0"] + rxq_args
            subprocess.run(cmd, env=env, check=True, stdout=open(f"{out}/{tag}.log", "w"), stderr=subprocess.STDOUT)
        else:
            tool = os.environ.get("KTQ_TOOL") or (f"{W}/build/tool-signs/exl3v3_tool" if variant == "ktq" else f"{W}/build/tool-rocm/exl3v3_tool")   # KTQ_TOOL: another ktquant build (w381)
            e2 = dict(env, LD_LIBRARY_PATH="/opt/rocm/lib")
            if variant == "ktq": e2["KTQ_SIGNS_DIR"] = f"{SIGNS}/{tag}"
            else: e2.pop("KTQ_SIGNS_DIR", None)
            os.makedirs(f"{out}/{tag}", exist_ok=True)
            cmd = [tool, "tensor", "--key", t["key"], "--hname", t["hname"], "--K", ",".join(kn(K) for K in Ks), "--warm", "--ckpt", CK, "--hess", HESS, "--hout", HOUT,
                   "--scaled-hessian", "--sigma", str(t["sigma_reg"]), "--seed", "0", "--out", f"{out}/{tag}/r"] + (["--tile-cd", "3"] if t["tile_cd"] else []) + os.environ.get("KTQ_TOOL_ARGS", "").split()   # KTQ_TOOL_ARGS: extra tool flags, e.g. "--block-order off"
            subprocess.run(cmd, env=e2, check=True, stdout=open(f"{out}/{tag}/tool.jsonl", "w"), stderr=open(f"{out}/{tag}/tool.err", "w"))
    return out


def baseline(outp):
    sys.path.insert(0, PIPE)
    ent = {}
    for name, d, kind in (("ours-prod", f"{W}/ours/prod", "rxq"), ("ours-noblk", f"{W}/ours/noblk", "rxq"), ("ktq-signs", f"{W}/ktq/signs", "ktq"), ("ktq-own", f"{W}/ktq/own", "ktq")):
        ent[name] = score(d, kind, name); print(name, len(ent[name]), "entries")
    json.dump({"version": 1, "built": time.strftime("%Y-%m-%d %H:%M"), "bench_set": os.path.basename(BSET), "entries": ent,
               "notes": "ours-prod = rxq quant production recipe (#117 block order on); ours-noblk = same with quant.block_order.enable=false (readers only; writers equal ours-prod); ktq-signs = ktquant c7c74eb with our torch sign draws; "
                        "ktq-own = ktquant with its splitmix64 signs. encode_s: ours = job wall (profiler on) minus save_wq stage, queue-contended box (load ~10); ktq = tool 'quantize' seconds. "
                        "Metrics definitions: see bench380.py docstring."}, open(outp, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("variant", choices=("rxq", "ktq", "ktq-own")); r.add_argument("--label"); r.add_argument("--tags"); r.add_argument("--ks")
    r.add_argument("--rxq-args", default=""); r.add_argument("--ref"); r.add_argument("--card", default="0")
    s = sub.add_parser("score"); s.add_argument("dir"); s.add_argument("kind", choices=("rxq", "ktq")); s.add_argument("variant"); s.add_argument("--tags"); s.add_argument("--ks")
    b = sub.add_parser("baseline"); b.add_argument("out")
    a = ap.parse_args()
    sp = lambda x: None if not x else x.split(",")
    spk = lambda x: None if not x else [float(v) for v in x.split(",")]
    if a.cmd == "baseline": baseline(a.out)
    elif a.cmd == "score": res = score(a.dir, a.kind, a.variant, sp(a.tags), spk(a.ks)); json.dump(res, open(f"{a.dir}/bench-scores.json", "w"), indent=1)
    else:
        label = a.label or f"{a.variant}-{time.strftime('%m%d-%H%M%S')}"
        out = encode(a.variant, label, sp(a.tags), spk(a.ks), a.rxq_args.split(), a.card)
        res = score(out, "rxq" if a.variant == "rxq" else "ktq", label, sp(a.tags), spk(a.ks)); json.dump(res, open(f"{out}/bench-scores.json", "w"), indent=1)
        compare(res, label, a.ref or {"rxq": "ours-prod", "ktq": "ktq-signs", "ktq-own": "ktq-own"}[a.variant])
