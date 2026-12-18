#!/usr/bin/env python3
"""splice_planes.py BASE.rad OUT.rad JOBDIR [JOBDIR ...] [--keys-from-dirs] [--compare] -- w299: a copy of BASE (a released EXL3-V3 container) with the
`record` (trellis words), `suh` and `svh` planes of the weights in the rxq job dirs (t-<key>.safetensors, optional c9-<key>.safetensors folded into svh as
rxq.swj.apply_level does: f16(f16(svh) * c)) replaced. Same K -> same plane sizes (asserted); nothing else in the file changes (rxq.pairs mixes proves it).
Layout (tools/qad/qad214/rad2level214.py): level trellis int16 [k/16, n/16, 16 K] = record u32 [rows/16, cols/16 * 8K]^T, i.e. record = trellis.transpose(1, 0, 2).
--compare: do not write; report per weight whether the job's planes equal BASE's (record / suh / svh) -- the reproduction check of a re-encode."""
import argparse, hashlib, json, os, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rad214 import Rad
from safetensors import safe_open

LP = "model.language_model.layers"
FAMN = {"self_attn.q_proj": "attn_qg", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
        "linear_attn.in_proj_qkv": "ssm_qkv", "linear_attn.in_proj_z": "ssm_z", "linear_attn.out_proj": "ssm_out"}


def weight_name(key):
    _, rest = key.split(".layers.", 1); layer, mod = rest.split(".", 1)
    return f"blk.{layer}.{FAMN[mod]}.weight"


def job_planes(files, key, c9dir):
    with safe_open(files[key], "pt") as f: t = {n.rsplit(".", 1)[1]: f.get_tensor(n).numpy() for n in f.keys() if n.startswith(key + ".")}
    tr, suh, svh = t["trellis"], t["suh"], t["svh"]
    assert tr.dtype == np.int16 and suh.dtype == np.float16 and svh.dtype == np.float16, (key, tr.dtype, suh.dtype, svh.dtype)
    c9 = os.path.join(c9dir[key], f"c9-{key}.safetensors") if key in c9dir else None
    if c9 and os.path.exists(c9):
        with safe_open(c9, "pt") as f: c = f.get_tensor("c").numpy(); r = f.get_tensor("r").numpy()
        assert c.shape == svh.shape and r.shape == suh.shape
        if not (r == 1).all(): suh = (suh.astype(np.float32) * r.astype(np.float32)).astype(np.float16)
        if not (c == 1).all(): svh = (svh.astype(np.float32) * c.astype(np.float32)).astype(np.float16)
    return np.ascontiguousarray(tr.transpose(1, 0, 2)).view("<u4").reshape(tr.shape[1], -1), suh, svh


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("jobs", nargs="+"); ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    files, c9dir = {}, {}
    for d in a.jobs:
        for f in os.listdir(d):
            if f.startswith("t-") and f.endswith(".safetensors"): k = f[2:-len(".safetensors")]; files[k] = os.path.join(d, f); c9dir[k] = d
    rad = Rad(a.base); res = {}
    for k in sorted(files):
        w = weight_name(k); e = rad.entries[w]
        rec, suh, svh = job_planes(files, k, c9dir)
        for role, new in (("record", rec), ("suh", suh), ("svh", svh)):
            po, pn = e.planes[role]
            nb = new.astype("<u4" if role == "record" else "<f2").tobytes()
            assert len(nb) == pn, f"{w} {role}: {len(nb)} vs {pn} bytes (K differs?)"
            res.setdefault(w, {})[role] = (hashlib.sha256(nb).digest() == hashlib.sha256(rad.read(w, role)).digest(), nb, po)
    summ = {w: {r: v[0] for r, v in d.items()} for w, d in res.items()}
    n_same = {r: sum(d[r] for d in summ.values()) for r in ("record", "suh", "svh")}
    print(json.dumps({"weights": len(res), "planes_identical_to_base": n_same}), flush=True)
    if a.compare:
        json.dump(summ, open(a.out, "w"), indent=1); return
    part = a.out + ".part"; shutil.copyfile(a.base, part)
    with open(part, "r+b") as f:
        for w, d in res.items():
            for role, (same, nb, po) in d.items():
                if not same: f.seek(po); f.write(nb)
    os.replace(part, a.out); print("wrote", a.out)


if __name__ == "__main__": main()
