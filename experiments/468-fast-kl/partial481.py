#!/usr/bin/env python3
"""partial481.py OUTDIR JOBS.json [--budget S] (box2 card): REAL KL with only a part of a level put into another one.
JOBS: [{"name", "base": spec, "with": spec, "layers": [lo, hi], "fam": "all" | "mix" | "mlp"}] (specs as in mkspecs481.py; base = bf16 allowed: {"stack": null}); reads slice K (150 documents) -> OUTDIR/<name>.json (kl_sum, rows per document, seconds)."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp")); sys.path.insert(0, "/data/w400/repo")
from ktquant_vjp import qlinear  # noqa: E402
from ktquant_vjp.data import Gold  # noqa: E402
from ktquant_vjp.model import Model  # noqa: E402
from ktqar.wsp.kl import kl_docs  # noqa: E402
from s481 import DEV, MIX, MLP, MODEL, Stack  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("jobs"); ap.add_argument("--budget", type=float, default=1200); ap.add_argument("--slice", default="/data/w436/data/slices/K"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); jobs = [j for j in json.load(open(a.jobs)) if not os.path.exists(f"{a.out}/{j['name']}.json")]; t0 = time.time()
    m = Model(MODEL, [DEV], shift_conv=True, log=lambda *x: None); g = Gold(a.slice); bf = {}; st = {}
    subs = [(L, s) for L in range(m.NL) for s in MIX[m.layer_types[L]] + MLP]
    for L, s in subs: bf[L, s] = m.layers[L].get_submodule(s)
    def stack(sp):
        k = json.dumps(sp, sort_keys=True)
        if k not in st: st[k] = Stack(sp)
        return st[k]
    cur = {}                                             # (layer, sub) -> what is in the model now
    def put(L, s, sp):
        want = "bf16" if sp["stack"] is None else json.dumps(sp, sort_keys=True)
        if cur.get((L, s), "bf16") == want: return
        if want == "bf16": q = bf[L, s]
        else:
            k = stack(sp); key = f"{m.L}.{L}.{s}"; q = qlinear.QLinear(key, k.raw(key), k.codebook, k.table(), DEV); q.to(DEV)
        p, n = s.rsplit(".", 1); setattr(m.layers[L].get_submodule(p), n, q); cur[L, s] = want
    for j in jobs:
        if time.time() - t0 > a.budget: print("budget used"); sys.exit(3)
        t = time.time(); lo, hi = j["layers"]
        for L, s in subs: put(L, s, j["with"] if lo <= L < hi and j["fam"] in ("all", "mix" if s in MIX[m.layer_types[L]] else "mlp") else j["base"])
        t1 = time.time(); r = kl_docs(m, g); r = {"kl_sum": [float(x) for x in r["kl_sum"]], "rows": [int(x) for x in r["rows"]], "swap_s": t1 - t, "read_s": time.time() - t1}
        json.dump(r, open(f"{a.out}/{j['name']}.json.part", "w")); os.replace(f"{a.out}/{j['name']}.json.part", f"{a.out}/{j['name']}.json")
        print(j["name"], sum(r["kl_sum"]) / sum(r["rows"]), f"swap {r['swap_s']:.0f}s read {r['read_s']:.0f}s", flush=True)


if __name__ == "__main__": main()
