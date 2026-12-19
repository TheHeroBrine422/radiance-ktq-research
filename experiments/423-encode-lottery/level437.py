#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""level437.py (w437, INDEX #423, box2) -- trunk levels in the read path's layout (w214 lv/2.50/trunk: q-L<l>.safetensors per layer + config / index / stamp).

  level437.py arm ARM [--base ARM0]      encodes -> /data/q27/w437/lv/ARM: every layer file rewritten with ARM's trellis / suh / svh (record u32 [nt, kt, 8K] ->
                                          trellis int16 [kt, nt, 16K], as ktq2arm380.py), all other tensors (norms, conv, A_log, ..., .mul1) = the shipped file's;
                                          a key ARM did not encode is taken from --base's level (partial arms: su-only / sv-only encodes of a few layers)
  level437.py mix NAME DEFAULT [LO-HI:ARM ...]   /data/q27/w437/lv/mix/NAME = symlinks: layer l's file from the ARM whose range holds l, else DEFAULT's
  level437.py part NAME BASE SRC LO-HI GROUP     BASE's level with only GROUP's linears (mlp / gu / down / mix / readers / writers) of layers LO-HI from SRC
Checks: shapes / dtypes equal the shipped tensor's (arm mode: only the trellis / suh / svh entries are replaced, so everything else is the shipped
file's tensors); level437.json records which arm each key / layer came from.  Writes .part then renames; a finished level (level437.json present) is skipped."""
import json, os, sys
import numpy as np

Q = "/data/q27"; W = f"{Q}/w437"; SHIP = f"{Q}/w214/lv/2.50/trunk"
CONT = {"attn_qg": "attn_qg", "attn_k": "attn_k", "attn_v": "attn_v", "attn_output": "attn_output", "ssm_qkv": "ssm_qkv", "ssm_z": "ssm_z", "ssm_out": "ssm_out",
        "ffn_gate": "ffn_gate_up", "ffn_up": "ffn_gate_up", "ffn_down": "ffn_down"}


def arm_level(arm, base=None):
    sys.path.insert(0, "/data/q27/w380/code/tools/pipeline")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from rxq import qwen35
    out = f"{W}/lv/{arm}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/level437.json"): print("level exists", out); return
    mp = json.load(open(f"{Q}/w214/lv/2.50/map214.json"))["weights"]
    rep = {"arm": arm, "base": base, "layers": {}}
    for f in sorted(os.listdir(SHIP)):
        d = f"{out}/{f}"
        if not f.startswith("q-L"):
            if not os.path.lexists(d): os.symlink(os.path.realpath(f"{SHIP}/{f}"), d)
            continue
        l = int(f[3:5])
        if os.path.exists(d) and not os.path.islink(d): continue          # layer written by an earlier (interrupted) run
        with safe_open(f"{SHIP}/{f}", "pt") as fh: old = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
        new = dict(old); src = {}
        for _, keys in qwen35.layer_plan(l):
            for key in keys:
                K = mp[f"blk.{l}.{CONT[qwen35.family(key)]}.weight"]["rate"]; Ks = "%g" % K
                e = f"{W}/enc/{arm}/{key}"
                if not os.path.exists(f"{e}/done"):
                    assert base, f"{arm}: {key} not encoded and no --base"
                    with safe_open(f"{W}/lv/{base}/{f}", "pt") as bf:
                        for t in ("trellis", "suh", "svh"): new[f"{key}.{t}"] = bf.get_tensor(f"{key}.{t}")
                    src[key] = base; continue
                suh = torch.from_numpy(np.fromfile(f"{e}/r.k{Ks}.suh.f16", np.uint16).view(np.int16).copy()).view(torch.float16)
                svh = torch.from_numpy(np.fromfile(f"{e}/r.k{Ks}.svh.f16", np.uint16).view(np.int16).copy()).view(torch.float16)
                rec = np.fromfile(f"{e}/r.k{Ks}.record.u32", np.uint32)
                nt, kt, nw = svh.numel() // 16, suh.numel() // 16, int(round(8 * K))
                assert rec.size == nt * kt * nw, (key, rec.size, nt, kt, nw)
                tr = torch.from_numpy(np.ascontiguousarray(rec.reshape(nt, kt, nw).transpose(1, 0, 2)).view(np.int16).reshape(kt, nt, 2 * nw).copy())
                for t, v in (("trellis", tr), ("suh", suh), ("svh", svh)):
                    o = old[f"{key}.{t}"]; assert o.dtype == v.dtype and o.shape == v.shape, (key, t, o.dtype, v.dtype, o.shape, v.shape)
                    new[f"{key}.{t}"] = v
                src[key] = arm
        if os.path.islink(d): os.remove(d)
        save_file(new, d + ".part", metadata=md or {}); os.replace(d + ".part", d)
        rep["layers"][f"L{l:02d}"] = src
        print(arm, "layer", l, "written", flush=True)
    json.dump(rep, open(f"{out}/level437.json.part", "w"), indent=0); os.replace(f"{out}/level437.json.part", f"{out}/level437.json")
    print("LEVEL", arm, "done", flush=True)


def mix_level(name, default, specs):
    out = f"{W}/lv/mix/{name}"; os.makedirs(out, exist_ok=True)
    rng = []
    for s in specs:
        r, arm = s.split(":"); lo, hi = map(int, r.split("-")); rng.append((lo, hi, arm))
    m = {}
    for f in sorted(os.listdir(f"{W}/lv/{default}")):
        if f == "level437.json": continue
        arm = default
        if f.startswith("q-L"):
            l = int(f[3:5]); arm = next((a for lo, hi, a in rng if lo <= l <= hi), default); m[f"L{l:02d}"] = arm
        src = os.path.realpath(f"{W}/lv/{arm}/{f}"); assert os.path.exists(f"{W}/lv/{arm}/level437.json"), f"level {arm} not finished"
        d = f"{out}/{f}"
        if os.path.lexists(d): os.remove(d)
        os.symlink(src, d)
    json.dump({"mix": name, "default": default, "specs": specs, "layers": m}, open(f"{out}/level437.json", "w"), indent=0)
    print("MIX", name, "done:", " ".join(specs) or "(default only)", flush=True)


GROUPS = {"mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), "gu": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",),
          "mix": ("self_attn.", "linear_attn."), "readers": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv",
          "linear_attn.in_proj_z", "mlp.gate_proj", "mlp.up_proj"), "writers": ("self_attn.o_proj", "linear_attn.out_proj", "mlp.down_proj")}


def part_level(name, base, src, rng, group):
    """/data/q27/w437/lv/mix/NAME: BASE's level with, in layers LO-HI, only the linears of GROUP (GROUPS: mlp / gu / down / mix (attention + GDN) / readers /
    writers) taken from SRC's level (their trellis / suh / svh); the other layers are symlinks to BASE's files"""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    out = f"{W}/lv/mix/{name}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/level437.json"): print("level exists", out); return
    lo, hi = map(int, rng.split("-")); pats = GROUPS[group]; rep = {}
    for f in sorted(os.listdir(f"{W}/lv/{base}")):
        if f == "level437.json": continue
        d = f"{out}/{f}"
        if not (f.startswith("q-L") and lo <= int(f[3:5]) <= hi):
            if os.path.lexists(d): os.remove(d)
            os.symlink(os.path.realpath(f"{W}/lv/{base}/{f}"), d); continue
        with safe_open(f"{W}/lv/{base}/{f}", "pt") as fh: new = {k: fh.get_tensor(k) for k in fh.keys()}; md = fh.metadata()
        moved = []
        with safe_open(f"{W}/lv/{src}/{f}", "pt") as fs:
            for k in fs.keys():
                stem, t = k.rsplit(".", 1)
                if t in ("trellis", "suh", "svh") and any(p in stem for p in pats): new[k] = fs.get_tensor(k); moved.append(k)
        if os.path.lexists(d): os.remove(d)
        save_file(new, d + ".part", metadata=md or {}); os.replace(d + ".part", d); rep[f[:5]] = sorted({m.rsplit(".", 1)[0] for m in moved})
    json.dump({"part": name, "base": base, "src": src, "layers": rng, "group": group, "moved": rep}, open(f"{out}/level437.json", "w"), indent=0)
    print("PART", name, "done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "arm":
        arm_level(sys.argv[2], sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else None)
    elif sys.argv[1] == "mix":
        mix_level(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "part":
        part_level(*sys.argv[2:7])
    else:
        sys.exit(__doc__)
