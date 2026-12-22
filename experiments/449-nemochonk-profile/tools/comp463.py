#!/usr/bin/env python3
"""comp463.py TRACEDIR... -- component shares from trace463.py's per-kernel times (rank 0 and rank 1 averaged). Run with python3 -I."""
import collections, json, os, subprocess, sys, tempfile

COMP = [  # first match wins
    ("all-reduce fused with residual / norm", ("^ar_", "^r4d_ar", "^mtp_ar", "aql_copy", "_exchange")),
    ("LM head", ("lm_wmma", "mvm_kernel")),
    ("MXFP4 experts", ("moe_mxfp4",)),
    ("KTQ experts", ("ktqi_moe",)),
    ("router / top-k / gather", ("router", "gather_wide", "moe_", "topk_scatter")),
    ("GDP (recurrent mixer)", ("gdp", "ple_conv")),
    ("sparse attention (DSA/SDSA/MQA) + KV", ("dsa", "mqa", "kv_", "sdsa", "attn", "score")),
    ("dense trunk GEMM", ("gemm", "ktqi_dense")),
    ("draft head shortlist / sampling", ("w2a8", "topk", "rowtopk", "pick", "sample", "rr_", "dflash", "mtp")),
    ("norm / quantize", ("rmsnorm", "layernorm", "quant", "norm")),
]


def comp(name):
    if "w2a8" in name:
        return "draft head shortlist / sampling"
    for c, keys in COMP:
        if any(name.startswith(k[1:]) if k[0] == "^" else k in name for k in keys):
            return c
    return "other (copies, step bookkeeping, embed)"


here = os.path.dirname(os.path.abspath(__file__))
for d in sys.argv[1:]:
    with tempfile.NamedTemporaryFile(suffix=".json") as tf:
        subprocess.run([sys.executable, "-I", f"{here}/trace463.py", d, "--json", tf.name], stdout=subprocess.DEVNULL, check=True)
        out = json.load(open(tf.name))
    for cell in sorted({o["cell"] for o in out}):
        oo = [o for o in out if o["cell"] == cell]
        n, s = len(oo), oo[0]["steps"]
        acc = collections.defaultdict(float)
        for o in oo:
            for k, v in o["kernels"].items():
                acc[comp(k)] += v["own_ms"] / s / n
        wall, busy = sum(o["wall_ms"] for o in oo) / n / s, sum(o["busy_ms"] for o in oo) / n / s
        print(f"\n== {os.path.basename(d.rstrip('/'))} ({cell}): {s:.0f} steps, step {wall:.2f} ms traced, GPU busy {busy:.2f}, gap {wall - busy:.2f}")
        for c, v in sorted(acc.items(), key=lambda kv: -kv[1]):
            print(f"  {v:9.2f} ms {100 * v / wall:5.1f}% of step  {c}")
        print(f"  {wall - busy:9.2f} ms {100 * (wall - busy) / wall:5.1f}% of step  gap (host, launches, copies)")
