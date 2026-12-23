# SPDX-License-Identifier: GPL-3.0-or-later
"""guard.py job ROOT MODEL ARM K SEED: encode the model's trunk with the CPU build of ktquant's tool under one arm, decode,
apply the post-encode variants and read KL(original || quantised) per evaluation document -> ROOT/res/MODEL/ARM-kK-sSEED.json.
ROOT holds build/ (and build-<name>/ for source patches), pack/MODEL/ (prep.py) and res/."""
import sys, os, json, time, shutil, subprocess, tempfile
import numpy as np

# arm -> tool differences. build: a binary built from patched source; flags: added; drop: removed; sigma: multiplier; hout: none | swap
ARMS = {
    "base": {},
    "nohout": {"hout": "none"},
    "noscaledh": {"drop": ["--scaled-hessian"]},
    "nopsp": {"drop": ["--psp-mode", "2"]},
    "norefit": {"flags": ["--no-refit"]},
    "dampx4": {"sigma": 4.0},
    "dampx025": {"sigma": 0.25},
    "houtswap": {"hout": "swap"},
    "badperm": {"build": "badperm"},
    "reduced": {"flags": ["--psp-members", "8", "--psp-rounds", "1"]},
}

def encode(root, pack, meta, arm, K, seed, work):
    a = ARMS.get(arm) if not arm.startswith("patch:") else {"build": arm[6:]}
    bin_ = f"{root}/build{'-' + a['build'] if 'build' in a else ''}/exl3v3_tool"
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("ENC_THREADS", "1"), "OMP_WAIT_POLICY": "passive"}
    keys = [t["key"] for t in meta["tensors"]]
    layers = sorted({t["layer"] for t in meta["tensors"]})
    out = {}
    for t in meta["tensors"]:
        key = t["key"]; pre = f"{work}/{key}"
        cmd = [bin_, "tensor", "--key", key, "--hname", key + ".input", "--K", K, "--ckpt", pack + "/ckpt", "--hess", pack + "/hess",
               "--sigma", str(t["sigma"] * a.get("sigma", 1.0)), "--seed", str(seed), "--out", pre, "--block-order", "auto"]
        hout = a.get("hout", "std")
        if hout != "none":
            if hout == "swap":   # the same tensor of the next layer: same shape, wrong output metric
                other = key.replace(f".layers.{t['layer']}.", f".layers.{layers[(layers.index(t['layer']) + 1) % len(layers)]}.")
                assert other != key and other in keys, other
                d = f"{work}/hout-{key}"; os.makedirs(d, exist_ok=True); shutil.copy(f"{pack}/hout/{other}.safetensors", f"{d}/{key}.safetensors")
            else: d = pack + "/hout"
            cmd += ["--hout", d]
        base = ["--scaled-hessian", "--psp-mode", "2"]
        for x in a.get("drop", []):
            if x in base: base.remove(x)
        cmd += base + (["--tile-cd", "3"] if t["tile_cd"] else []) + a.get("flags", [])
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode: raise RuntimeError(f"encode failed: {' '.join(cmd)}\n{p.stderr[-2000:]}")
        info = json.loads(p.stdout.splitlines()[0])
        m = int(round(float(K) * 16))
        dec = subprocess.run([f"{root}/build/tinytool", "decode", str(t["n"]), str(t["k"]), str(m), f"{pre}.k{K}.record.u32", f"{pre}.k{K}.suh.f16",
                              f"{pre}.k{K}.svh.f16", pre + ".q.f32", pre + ".svh.f32"], env=env, capture_output=True, text=True)
        if dec.returncode: raise RuntimeError("decode failed " + key + dec.stderr[-500:])
        out[key] = {"Q": np.fromfile(pre + ".q.f32", np.float32).reshape(t["n"], t["k"]), "svh": np.fromfile(pre + ".svh.f32", np.float32),
                    "proxy": info["proxy_record"], "proxy_2s": info["proxy_2s"]}
    return out, env

def rescale(Q, svh, c):
    """svh <- f16(svh c), as swj_apply does it, applied to the decoded rows"""
    new = (svh * c.astype(np.float32)).astype(np.float16).astype(np.float32)
    return Q * np.where(svh != 0, new / np.where(svh == 0, 1, svh), 1.0)[:, None]

def swj(root, pack, meta, enc, W, work, env, betas):
    """-> {beta: {key: Q}} for the gated layers; beta None = no swj"""
    import torch
    res = {b: {} for b in betas}
    gates = [t for t in meta["tensors"] if t["family"] == "mlp_gate"]
    for g in gates:
        gk = g["key"]; uk = gk.replace("gate_proj", "up_proj"); n, k = g["n"], g["k"]
        for name, arr in (("wg", W[gk]), ("wu", W[uk]), ("qg", enc[gk]["Q"]), ("qu", enc[uk]["Q"])):
            np.ascontiguousarray(arr, np.float32).tofile(f"{work}/{name}.f32")
        p = subprocess.run([f"{root}/build/tinytool", "swj", f"{pack}/acts/{gk}.f32", str(k), str(n), f"{work}/wg.f32", f"{work}/wu.f32",
                            f"{work}/qg.f32", f"{work}/qu.f32", f"{work}/c.f32"], env=env, capture_output=True, text=True)
        if p.returncode: raise RuntimeError("swj failed " + p.stderr[-500:])
        c = np.fromfile(f"{work}/c.f32", np.float32); cg, cu = c[:n], c[n:]
        x = torch.from_numpy(np.fromfile(f"{pack}/acts/{gk}.f32", np.float32).reshape(-1, k))
        with torch.no_grad():
            a = torch.nn.functional.silu(x @ torch.from_numpy(W[gk]).T) * (x @ torch.from_numpy(W[uk]).T)
            pr = torch.nn.functional.silu(torch.from_numpy(cg) * (x @ torch.from_numpy(enc[gk]["Q"].astype(np.float32)).T)) * (x @ torch.from_numpy(enc[uk]["Q"].astype(np.float32)).T)
            saa, sap, spp = (a * a).sum(0).double(), (a * pr).sum(0).double(), (pr * pr).sum(0).double()
        ok = ((spp > 1e-30) & (sap > 0.5 * (saa * spp).clamp_min(0).sqrt())).numpy()
        inv = (saa * spp / (sap * sap).clamp_min(1e-300)).numpy()      # 1 / rho^2, the least-squares shrink (w460's gate_beta)
        for b in betas:
            cgb = np.where(ok, cg * inv ** b, cg).clip(0.5, 2.0) if b else cg
            res[b][gk] = rescale(enc[gk]["Q"], enc[gk]["svh"], cgb); res[b][uk] = rescale(enc[uk]["Q"], enc[uk]["svh"], cu)
    return res

class Eval:
    def __init__(self, pack, meta):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(meta["model"], dtype=torch.float32, attn_implementation="sdpa").eval()
        self.ids = torch.from_numpy(np.load(pack + "/eval.npy")); self.p = np.load(pack + "/prob.npy", mmap_mode="r"); self.plogp = torch.from_numpy(np.load(pack + "/plogp.npy"))
        self.W = {t["key"]: self.model.get_submodule(t["key"]).weight.detach().numpy().copy() for t in meta["tensors"]}
    def kl(self, Q, bs=4):
        torch = self.torch
        for k, w in Q.items(): self.model.get_submodule(k).weight.data.copy_(torch.from_numpy(np.ascontiguousarray(w, np.float32)))
        out = []
        with torch.no_grad():
            for s in range(0, len(self.ids), bs):
                z = self.model(input_ids=self.ids[s:s + bs], use_cache=False).logits
                p = torch.from_numpy(np.array(self.p[s:s + bs]))
                cross = torch.einsum("btv,btv->bt", p, z)
                out += (self.plogp[s:s + bs] - cross.double() + torch.logsumexp(z, -1).double()).mean(-1).tolist()
        return out

def job(root, mname, arm, K, seed):
    import torch
    torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "1")))
    out = f"{root}/res/{mname}/{arm.replace(':', '-')}-k{K}-s{seed}.json"
    if os.path.exists(out): return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pack = f"{root}/pack/{mname}"; meta = json.load(open(pack + "/meta.json"))
    work = tempfile.mkdtemp(prefix="j-", dir=root + "/tmp")
    try:
        t0 = time.time()
        enc, env = encode(root, pack, meta, arm, K, seed, work)
        t_enc = time.time() - t0; cpu = os.times().children_user + os.times().children_system
        ev = Eval(pack, meta)
        plain = {k: v["Q"] for k, v in enc.items()}
        variants = {}
        if any(t["family"] == "mlp_gate" for t in meta["tensors"]):
            betas = [0.0, 0.5, 1.5, 2.0] if arm == "base" else [0.0]
            s = swj(root, pack, meta, enc, ev.W, work, env, betas)
            variants["main"] = {**plain, **s[0.0]}
            if arm == "base":
                variants["noswj"] = plain
                for b in betas[1:]: variants[f"beta{b:g}"] = {**plain, **s[b]}
        else: variants["main"] = plain
        if arm == "base": variants["scale105"] = {k: v * np.float32(1.05) for k, v in variants["main"].items()}
        t1 = time.time()
        kl = {name: ev.kl(Q) for name, Q in variants.items()}
        r = {"model": mname, "arm": arm, "K": K, "seed": seed, "kl": kl, "encode_s": t_enc, "encode_cpu_s": cpu, "eval_s": time.time() - t1,
             "proxy": {k: v["proxy"] for k, v in enc.items()}}
        with open(out + ".part", "w") as f: json.dump(r, f)
        os.replace(out + ".part", out)
        print(out, {n: float(np.mean(v)) for n, v in kl.items()}, f"encode {t_enc:.0f}s cpu {cpu:.0f}s eval {r['eval_s']:.0f}s", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    assert sys.argv[1] == "job"
    os.makedirs(sys.argv[2] + "/tmp", exist_ok=True)
    job(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
