#!/usr/bin/env python3
"""s481.py STORE SPECS.json OUTDIR [--layers LO:HI] (box2 card): per level and layer, run ONE decoder layer with the level's tensors on the stored input and project the error on the stored gradients.

  STORE = store481.py's directory (the expansion POINT).  For level X, layer L, every position t:   s[c, t] = g_c(L+1, t) . (f_L^X(h_L)(t) - ref(t))
  ref = bf16 layer on the stored h_L ("e", the level's own error at this input).  With a student point also the student's own layer output: s of the CHANGE = s(X) - s(point), both against the same ref, so
  the point itself is stored as level "__point".
SPECS: [{"name", "stack": [level dirs, later overrides earlier], "scales": optional safetensors with suh / svh (w464) or a directory of <key>.svh.f16 (w448 / w460)}]
OUTDIR/<name>/L<NN>.npz: s f32 [C, T] (C = the store's gradients: gF0.., gK), d2 f32 [T] = |error|^2 (squared error for comparison).  A level / layer with a file is skipped (restartable)."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import levels, qlinear  # noqa: E402

MODEL = "/data/w436/model"
MIX = {"full_attention": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"], "linear_attention": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]}
MLP = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
DEV = torch.device(os.environ.get("W481_DEV", "cuda:0"))


class Scales:
    """scale overrides of a level: get(key, 'suh' | 'svh') -> f32 tensor or None"""
    def __init__(self, path):
        self.path, self.f = path, None
        if path and not os.path.isdir(path):
            from safetensors import safe_open
            self.f = safe_open(path, "pt"); self.keys = set(self.f.keys())

    def get(self, key, w):
        if self.path is None: return None
        if self.f is not None: return self.f.get_tensor(f"{key}.{w}").float() if f"{key}.{w}" in self.keys else None
        p = f"{self.path}/{key}.{w}.f16"
        return torch.from_numpy(np.fromfile(p, np.float16).astype(np.float32)) if os.path.exists(p) else None


def set_scales(mods, path):
    sc = Scales(path); n = 0
    for k, q in mods.items():
        for w in ("suh", "svh"):
            v = sc.get(k, w)
            if v is not None: assert v.shape == getattr(q, w).shape; getattr(q, w).copy_(v.to(getattr(q, w).device)); n += 1
    assert n, path
    return n


class Stack:
    def __init__(self, spec):
        cb = lambda p: None if os.path.exists(f"{p}/stamp.json") or os.path.exists(f"{p}/assembled.json") else "mad"
        self.levs = [levels.Level(p, "cpu", codebook=cb(p)) for p in spec["stack"]]; self.sc = Scales(spec.get("scales")); self.codebook = self.levs[0].codebook

    def raw(self, key):
        lv = next(l for l in reversed(self.levs) if f"{key}.trellis" in l.ix); r = lv.raw(key)
        for w in ("suh", "svh"):
            v = self.sc.get(key, w)
            if v is not None: r[w] = v.half()
        return r

    def table(self): return self.levs[0].table_on(DEV)

    def src(self, key): return next(l.d for l in reversed(self.levs) if f"{key}.trellis" in l.ix)


def bf(a): return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).to(DEV).view(torch.bfloat16)


def mixer(ly, adapter, x, kw):
    h = ly.input_layernorm(x); cache = adapter.new_cache(None, 0, False)
    if ly.block_type == "linear_attention": return ly.linear_attn(hidden_states=h, cache_params=cache, attention_mask=None)
    return ly.self_attn(hidden_states=h, attention_mask=None, position_ids=kw["position_ids"], past_key_values=cache, position_embeddings=kw["position_embeddings"])[0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("specs"); ap.add_argument("out"); ap.add_argument("--layers", default="0:24"); ap.add_argument("--budget", type=float, default=1200)
    a = ap.parse_args()
    from ktquant_vjp.model import Model
    R = json.load(open(f"{a.store}/rows.json")); off = R["offsets"]; T = R["T"]; ND = len(R["lens"]); specs = json.load(open(a.specs)); t00 = time.time()
    if R["student"]: specs = [{"name": "__point", "stack": [R["level"]], "scales": R["scales"]}] + specs
    cols = [f"gF{k}" for k in range(R["k"])] + (["gK"] if R["student"] else [])
    m = Model(MODEL, [DEV], shift_conv=True, log=lambda *x: None); lo, hi = map(int, a.layers.split(":"))
    st = {}
    for L in range(lo, hi):
        todo = [s for s in specs if not os.path.exists(f"{a.out}/{s['name']}/L{L:02d}.npz")]
        if not todo: continue
        if time.time() - t00 > a.budget: print("budget used, layers left"); sys.exit(3)
        t0 = time.time(); ly, lt = m.layers[L], m.layer_types[L]; pre = f"{m.L}.{L}."
        h = bf(np.load(f"{a.store}/h{L:02d}.npy", mmap_mode="r")); g = [bf(np.load(f"{a.store}/{c}_{L + 1:02d}.npy", mmap_mode="r")) for c in cols]
        subs = MIX[lt] + MLP; orig = {s: ly.get_submodule(s) for s in subs}; t_load = time.time() - t0
        def put(mods):
            for s, q in mods.items(): p, n = s.rsplit(".", 1); setattr(ly.get_submodule(p), n, q)
        cache, tab = {}, {}                                                    # decoded integers per level directory: scale-only levels share them
        def build(st_):
            out = {}
            for s in subs:
                r = st_.raw(pre + s); hsh = st_.src(pre + s)
                if (s, hsh) not in cache:
                    tab.setdefault(st_.codebook, st_.levs[0].table_on(DEV))
                    q = qlinear.QLinear(pre + s, r, st_.codebook, tab[st_.codebook], DEV); q.to(DEV); cache[s, hsh] = q
                b = cache[s, hsh]; q = object.__new__(qlinear.QLinear); q.__dict__.update(b.__dict__); q._buffers = dict(b._buffers)
                q._buffers["suh"], q._buffers["svh"] = r["suh"].float().to(DEV), r["svh"].float().to(DEV); out[s] = q
            return out
        mods, mixkey = {}, {}
        for s in todo:
            if s["name"] not in st: st[s["name"]] = Stack(s)
            mods[s["name"]] = q = build(st[s["name"]])
            mixkey[s["name"]] = tuple((id(q[x]._buffers["wq"]), q[x].suh.cpu().numpy().tobytes(), q[x].svh.cpu().numpy().tobytes()) for x in MIX[lt])
        order = sorted(todo, key=lambda s: hash(mixkey[s["name"]])); S = {s["name"]: torch.zeros(len(cols), T, device=DEV) for s in todo}; D2 = {s["name"]: torch.zeros(T, device=DEV) for s in todo}
        with qlinear.device_context(DEV):
            for i in range(ND):
                s, e = off[i], off[i + 1]; x = h[s:e][None]; kw = m.adapter.layer_kwargs(m.rotary[DEV], x, 0, None)
                put(orig); mid = x + mixer(ly, m.adapter, x, kw); ref = (mid + ly.mlp(ly.post_attention_layernorm(mid)))[0].float(); last = None
                gd = [q[s:e].float() for q in g]
                for sp in order:
                    n = sp["name"]; put(mods[n])
                    if mixkey[n] != last: mq = x + mixer(ly, m.adapter, x, kw); last = mixkey[n]
                    d = (mq + ly.mlp(ly.post_attention_layernorm(mq)))[0].float() - ref
                    for c in range(len(cols)): S[n][c, s:e] = (gd[c] * d).sum(1)
                    D2[n][s:e] = (d * d).sum(1)
        put(orig)
        for s in todo:
            n = s["name"]; os.makedirs(f"{a.out}/{n}", exist_ok=True); p = f"{a.out}/{n}/L{L:02d}.npz"
            np.savez(p + ".part.npz", s=S[n].cpu().numpy(), d2=D2[n].cpu().numpy()); os.replace(p + ".part.npz", p)
        print(f"layer {L} {len(todo)} levels, {len(cache)} decoded tensors, load {t_load:.0f}s, total {time.time() - t0:.0f}s", flush=True)
        del h, g, mods, cache, S, D2; torch.cuda.empty_cache()
    print(f"done {time.time() - t00:.0f}s")


if __name__ == "__main__": main()
