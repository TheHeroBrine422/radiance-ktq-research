#!/usr/bin/env python3
"""rc355.py (w355) -- real-tensor check of finalist codes vs mad: w278's step-2 harness (w77's held-out proxy on one aligned
128-row block of a rotated 27B tensor: H_A for the quantiser, error rel = tr(dW H dW^T) / tr(W H W^T) under the held-out
H_B1 + H_B2), with the tile encoder swapped for each code's value table (libviterbi, L16; tail-biting two-pass at integer K
with S2_TB=1, w278's out-tb protocol; fractional K through its shift pattern, free start). V = 1 codes only (pair codes: w278's pairvit).

  python3 rc355.py tables SPECS.txt CS355 OUTDIR          dump each spec's L16 table (cs355 dump) -> OUTDIR/c<i>.i16 + index.tsv (mad = c0)
  python3 rc355.py jobs OUTDIR JOBS.txt [Ks]              one job line per (tensor, K): the 20 tensors of w278 x Ks (default 2,2.5,3,3.5,4,5)
  python3 rc355.py run JOBS.txt OUTDIR [--par 24]         run (restartable: a job is done when OUTDIR/res/<job>.jsonl exists)
  python3 rc355.py report OUTDIR                          per (code, K): mean log-ratio of rel.B vs mad over tensors (as bits: -log4),
                                                          per family, bootstrap 90 % CI over tensors
  one job (internal): python3 rc355.py job LAYER TENSOR SAMPLE K OUTDIR
Env (colo): source /data/work/w278/env.sh (E3_CKPT, E3_HESS, W77_HA / HB1 / HB2, SETTLE_CACHE, W278_ROOT) and S2_TB=1.
"""
import json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

TENSORS = [(10, "ffn_gate_up"), (43, "ffn_gate_up"), (62, "ffn_gate_up"), (2, "ffn_down"), (30, "ffn_down"), (63, "ffn_down"),
           (2, "ssm_qkv"), (30, "ssm_qkv"), (10, "ssm_z"), (62, "ssm_z"), (10, "ssm_out"), (50, "ssm_out"), (3, "attn_qg"), (43, "attn_qg"),
           (11, "attn_k"), (63, "attn_k"), (7, "attn_v"), (59, "attn_v"), (19, "attn_output"), (63, "attn_output")]   # w278 step 2's set, sample 0
SCALE0 = {1: 0.88, 2: 1.01825, 2.5: 1.03425, 3: 1.05216, 3.5: 1.09, 4: 1.12804, 5: 1.15}   # src/spec355.h base_scale


def cmd_tables(specs, cs, out):
    os.makedirs(out, exist_ok=True)
    mad = "v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f"
    sp = [mad] + [l.strip() for l in open(specs) if l.strip() and not l.startswith("#") and l.strip() != mad and l.startswith("v=1")]
    sp = list(dict.fromkeys(sp))
    with open(os.path.join(out, "index.tsv"), "w") as f:
        for i, s in enumerate(sp):
            p = os.path.join(out, f"c{i}.i16")
            if not os.path.exists(p): subprocess.run([cs, "dump", f"code={s}", "L=16", f"out={p}"], check=True)
            f.write(f"c{i}\t{s}\n")
    print(f"{len(sp)} tables -> {out}")


def cmd_jobs(out, jobs, Ks):
    with open(jobs, "w") as f:
        for K in Ks:
            for layer, t in TENSORS: f.write(f"{layer} {t} 0 {K} {out}\n")


def load_cb(path):
    q = np.fromfile(path, dtype=np.int16).astype(np.float64)
    return np.ascontiguousarray((q - q.mean()) / q.std(), dtype=np.float32)


def cmd_job(layer, tensor, sample, K, out):
    root = os.environ["W278_ROOT"]
    sys.path[:0] = [os.path.join(root, "experiments", "278-code-ledger", "step2")]
    import step2 as S2   # w278's harness (imports settle77 / settle / trellis / e3 from W278_ROOT)
    import trellis
    idx = [l.rstrip("\n").split("\t") for l in open(os.path.join(out, "index.tsv"))]
    res = os.path.join(out, "res", f"{layer}-{tensor}-s{sample}-K{K}.jsonl")
    if os.path.exists(res): return
    os.makedirs(os.path.dirname(res), exist_ok=True)
    cbs = {name: load_cb(os.path.join(out, name + ".i16")) for name, _ in idx}
    def encoder(arm, Kx):
        if S2.TB: os.environ["E3_TB"] = "1"
        cb = cbs[arm]; return lambda t: trellis.vit(t, cb, Kx)
    S2.encoder = encoder
    S2.C0 = {(name, K): SCALE0.get(K, 1.0) for name, _ in idx}
    os.environ["S2_ARMS"] = ",".join(name for name, _ in idx)
    tmp = res + ".tmp"
    sys.argv = ["step2.py", str(layer), tensor, str(sample), str(K), tmp]
    S2.main()
    with open(res + ".part", "w") as f:
        for l in open(tmp):
            o = json.loads(l); o["spec"] = dict(idx)[o["arm"]]; f.write(json.dumps(o) + "\n")
    os.replace(res + ".part", res); os.remove(tmp)


def cmd_run(jobs, par):
    lines = [l.split() for l in open(jobs) if l.strip()]
    def one(a):
        layer, t, s, K, out = a
        if os.path.exists(os.path.join(out, "res", f"{layer}-{t}-s{s}-K{K}.jsonl")): return
        subprocess.run([sys.executable, os.path.abspath(__file__), "job", layer, t, s, K, out], stdout=subprocess.DEVNULL,
                       stderr=open(os.path.join(out, "jobs.err"), "a"))
    with ThreadPoolExecutor(par) as ex: list(ex.map(one, lines))


def cmd_report(out):
    rows = []
    for f in sorted(os.listdir(os.path.join(out, "res"))):
        if f.endswith(".jsonl"): rows += [json.loads(l) for l in open(os.path.join(out, "res", f))]
    by = {}
    for r in rows: by.setdefault((r["layer"], r["w"], float(r["bits"])), {})[r["arm"]] = r
    idx = dict(l.rstrip("\n").split("\t") for l in open(os.path.join(out, "index.tsv")))
    print("| code | K | tensors | dK real (−log4 of the rel.B ratio vs mad, mean over tensors) [90 % CI] | per family |")
    print("|---|---|---|---|---|")
    for arm in sorted(idx, key=lambda a: int(a[1:])):
        if arm == "c0": continue
        for K in sorted(set(k[2] for k in by)):
            d = [(k[1], -math.log(v[arm]["rel"]["B"] / v["c0"]["rel"]["B"]) / math.log(4)) for k, v in by.items() if k[2] == K and arm in v and "c0" in v]
            if not d: continue
            x = np.array([v for _, v in d]); rs = np.random.RandomState(0); bs = [x[rs.randint(0, len(x), len(x))].mean() for _ in range(2000)]
            fam = {}
            for t, v in d: fam.setdefault(t, []).append(v)
            print(f"| `{idx[arm]}` | {K:g} | {len(x)} | {x.mean():+.4f} [{np.quantile(bs, 0.05):+.4f}, {np.quantile(bs, 0.95):+.4f}] | "
                  + ", ".join(f"{t} {np.mean(v):+.3f}" for t, v in sorted(fam.items())) + " |")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "tables": cmd_tables(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "jobs": cmd_jobs(sys.argv[2], sys.argv[3], [float(k) for k in (sys.argv[4] if len(sys.argv) > 4 else "2,2.5,3,3.5,4,5").split(",")])
    elif c == "run": cmd_run(sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 24)
    elif c == "report": cmd_report(sys.argv[2])
    elif c == "job": cmd_job(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6])
