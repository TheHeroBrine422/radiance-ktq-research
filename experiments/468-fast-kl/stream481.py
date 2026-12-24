#!/usr/bin/env python3
"""stream481.py WORK --model DIR --docs a.jsonl,b.jsonl --specs S.json --out SDIR [--k 1] [--point SPEC.json] [--budget S] (one card, any model size): store481.py + s481.py in one pass, one decoder layer on the card at a time.

  1. forward: h_L at every boundary of the POINT (bf16, or a level given by --point) -> WORK/h{L}.npy (kept: the next batch of levels starts at step 2)
  2. seeds: d loss / d h_last (sampled labels, k draws; student point also the exact KL gradient, which needs the bf16 forward: WORK/r{L}.npy, only the last one kept) -> WORK/seed_*.npy (kept)
  3. backward, layer NL-1 .. 0: with g_{L+1} in memory, run layer L of every level on the stored h_L -> SDIR/<level>/L<NN>.npz (same content as s481.py), then g_L = J_L^T g_{L+1}; g saved every 8 layers of a batch
Restartable at every layer; exit 3 = budget used, call again.  Student point: 'e' is measured against the bf16 layer at the student's input, as in s481.py ("__point" is added to the levels)."""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import qlinear  # noqa: E402
from ktquant_vjp.arch import adapter_for  # noqa: E402
from ktquant_vjp.jsonio import jload  # noqa: E402
from s481 import DEV, MIX, MLP, Stack, mixer  # noqa: E402

BF = torch.bfloat16


class Net:
    """the bf16 checkpoint, one layer at a time"""
    def __init__(self, d):
        from transformers import AutoConfig
        full = AutoConfig.from_pretrained(d); self.d, self.ad = d, adapter_for(full); self.cfg = self.ad.text_config(full); self.ad.install_runtime(self.cfg, shift_conv=True)
        self.wm = jload(f"{d}/model.safetensors.index.json")["weight_map"]; self.P = self.ad.key_prefix(self.wm); self.types = self.ad.layer_types(self.cfg); self.NL = self.cfg.num_hidden_layers; self.H = self.cfg.hidden_size
        self.rot = self.ad.build_rotary(self.cfg, DEV)

    def get(self, keys, strip):
        from safetensors import safe_open
        o = {}
        for k in keys:
            with safe_open(f"{self.d}/{self.wm[k]}", "pt") as f: o[k[len(strip):]] = f.get_tensor(k).to(BF).to(DEV)
        return o

    def layer(self, L):
        pre = f"{self.P}layers.{L}."; ly = self.ad.build_layer(self.cfg, L); ly.load_state_dict(self.get([k for k in self.wm if k.startswith(pre)], pre), strict=True, assign=True)
        return ly.to(DEV).eval().requires_grad_(False)

    def kw(self, x): return self.ad.layer_kwargs(self.rot, x, 0, self.ad.new_cache(None, 0, False))

    def tail(self):
        n = self.ad.build_final_norm(self.cfg); n.load_state_dict(self.get([f"{self.P}norm.weight"], f"{self.P}norm."), assign=True); hk = self.ad.head_key(self.P, self.wm)
        return n.to(DEV).requires_grad_(False), self.get([hk], "")[hk]


def np16(t): return t.to(BF).view(torch.int16).cpu().numpy().view(np.uint16)
def t16(a): return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).to(DEV).view(BF)
def save(p, a): np.save(p + ".part.npy", a); os.replace(p + ".part.npy", p)


def quant(net, ly, L, st, cache=None):
    """{sub: QLinear} of level st for layer L; levels that only change scales share the decoded integers"""
    out = {}
    for s in MIX[net.types[L]] + MLP:
        key = f"{net.P}layers.{L}.{s}"; r = st.raw(key); c = (s, st.src(key)); cache = {} if cache is None else cache
        if c not in cache: q = qlinear.QLinear(key, r, st.codebook, st.table(), DEV); q.to(DEV); cache[c] = q
        b = cache[c]; q = object.__new__(qlinear.QLinear); q.__dict__.update(b.__dict__); q._buffers = dict(b._buffers); q._buffers["suh"], q._buffers["svh"] = r["suh"].float().to(DEV), r["svh"].float().to(DEV); out[s] = q
    return out


def put(ly, mods):
    for s, q in mods.items(): p, n = s.rsplit(".", 1); setattr(ly.get_submodule(p), n, q)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("--model", required=True); ap.add_argument("--docs", required=True); ap.add_argument("--specs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--point"); ap.add_argument("--budget", type=float, default=1200); ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=481); a = ap.parse_args()
    t00 = time.time(); W = a.work; os.makedirs(W, exist_ok=True); docs = []
    for f in a.docs.split(","): docs += [dict(json.loads(l), part=os.path.basename(f)[:-6]) for l in list(open(f))[:a.limit]]
    lens = [len(d["tokens"]) for d in docs]; off = np.concatenate([[0], np.cumsum(lens)]); T = int(off[-1]); net = Net(a.model); NL = net.NL
    pt = json.load(open(a.point)) if a.point else None; cols = [f"F{k}" for k in range(a.k)] + (["K"] if pt else [])
    def over():
        if time.time() - t00 > a.budget: print("budget used", flush=True); sys.exit(3)
    def fwd(tag, spec):
        if os.path.exists(f"{W}/{tag}{NL:02d}.npy"): return
        L0 = max((L for L in range(1, NL + 1) if os.path.exists(f"{W}/{tag}{L:02d}.npy")), default=0); st = Stack(spec) if spec else None
        if L0 == 0:
            from safetensors import safe_open
            k = f"{net.P}embed_tokens.weight"
            with safe_open(f"{net.d}/{net.wm[k]}", "pt") as f: x = f.get_slice(k)[:].to(BF)[torch.from_numpy(np.concatenate([d["tokens"] for d in docs]).astype(np.int64))].to(DEV)
            save(f"{W}/{tag}00.npy", np16(x))
        else: x = t16(np.load(f"{W}/{tag}{L0:02d}.npy"))
        for L in range(L0, NL):
            over(); ly = net.layer(L)
            if st: put(ly, quant(net, ly, L, st))
            y = torch.empty_like(x)
            with torch.no_grad(), qlinear.device_context(DEV):
                for i in range(len(docs)): s, e = off[i], off[i + 1]; q = x[s:e][None]; y[s:e] = ly(q, **net.kw(q))[0]
            x = y; save(f"{W}/{tag}{L + 1:02d}.npy", np16(x))
            if tag == "r" and L: os.remove(f"{W}/{tag}{L:02d}.npy")
        print(f"forward {tag} {time.time() - t00:.0f}s", flush=True)
    fwd("h", pt)
    if pt: fwd("r", None)
    if not os.path.exists(f"{W}/rows.json"):
        norm, head = net.tail(); h = t16(np.load(f"{W}/h{NL:02d}.npy")); hr = t16(np.load(f"{W}/r{NL:02d}.npy")) if pt else None
        scored, klrow = np.zeros(T, bool), np.zeros(T, np.float32); G = torch.Generator(device=DEV).manual_seed(a.seed); S = {c: torch.zeros(T, net.H, dtype=BF, device=DEV) for c in cols}
        for i, d in enumerate(docs): scored[off[i] + np.nonzero(np.asarray(d["gen"], bool)[1:])[0]] = True
        J = torch.from_numpy(np.nonzero(scored)[0]).to(DEV)
        for c in range(0, len(J), 128):
            j = J[c:c + 128]; leaf = h[j].detach().requires_grad_(True); lp = torch.log_softmax(F.linear(norm(leaf), head).float(), -1); p = lp.detach().exp()
            for k in range(a.k): S[f"F{k}"][j] = torch.autograd.grad(-lp.gather(1, torch.multinomial(p, 1, generator=G)).sum(), leaf, retain_graph=True)[0].to(BF)
            if pt:
                with torch.no_grad(): lr = torch.log_softmax(F.linear(norm(hr[j]), head).float(), -1)
                kl = (lr.exp() * (lr - lp)).sum(1); S["K"][j] = torch.autograd.grad(kl.sum(), leaf)[0].to(BF); klrow[j.cpu().numpy()] = kl.detach().float().cpu().numpy()
        for c in cols: save(f"{W}/seed_{c}.npy", np16(S[c]))
        np.save(f"{W}/scored.npy", scored); np.save(f"{W}/klrow.npy", klrow)
        json.dump({"docs": [d["doc"] for d in docs], "category": [d["category"] for d in docs], "part": [d["part"] for d in docs], "lens": lens, "offsets": off.tolist(), "T": T, "hidden": net.H, "layers": NL, "k": a.k, "student": bool(pt),
                   "point": pt, "scored": int(scored.sum()), "kl": float(klrow.sum() / scored.sum())}, open(f"{W}/rows.json.part", "w")); os.replace(f"{W}/rows.json.part", f"{W}/rows.json")
        del S, h, norm, head; torch.cuda.empty_cache(); print(f"seeds {time.time() - t00:.0f}s", flush=True)
    specs = json.load(open(a.specs)); specs = ([dict(pt, name="__point")] if pt else []) + specs
    f = lambda n, L: f"{a.out}/{n}/L{L:02d}.npz"
    specs = [s for s in specs if not all(os.path.exists(f(s["name"], L)) for L in range(NL))]
    if not specs: print("nothing to do"); return
    tag = hashlib.sha256(json.dumps([s["name"] for s in specs]).encode()).hexdigest()[:8]; st = {s["name"]: Stack(s) for s in specs}
    top = max(L for L in range(NL) if any(not os.path.exists(f(s["name"], L)) for s in specs)); cks = [L for L in range(top + 1, NL) if all(os.path.exists(f"{W}/g{L:02d}_{c}.npy") for c in cols)]; L1 = min(cks) if cks else NL
    g = [t16(np.load(f"{W}/seed_{c}.npy" if L1 == NL else f"{W}/g{L1:02d}_{c}.npy")) for c in cols]
    for L in range(L1 - 1, -1, -1):
        if L < L1 - 1 and time.time() - t00 > a.budget:
            for c, q in zip(cols, g): save(f"{W}/g{L + 1:02d}_{c}.npy", np16(q))
            over()
        t0 = time.time(); ly = net.layer(L); h = t16(np.load(f"{W}/h{L:02d}.npy")); subs = MIX[net.types[L]] + MLP; bf = {s: ly.get_submodule(s) for s in subs}; todo = [s["name"] for s in specs if not os.path.exists(f(s["name"], L))]
        cache = {}; mods = {n: quant(net, ly, L, st[n], cache) for n in todo}
        mk = {n: tuple((id(mods[n][s]._buffers["wq"]), mods[n][s].suh.cpu().numpy().tobytes(), mods[n][s].svh.cpu().numpy().tobytes()) for s in MIX[net.types[L]]) for n in todo}; order = sorted(todo, key=lambda n: hash(mk[n]))
        S = {n: torch.zeros(len(cols), T, device=DEV) for n in todo}; D2 = {n: torch.zeros(T, device=DEV) for n in todo}; g2 = [torch.empty_like(q) for q in g]; pmods = quant(net, ly, L, st["__point"] if "__point" in st else Stack(pt), cache) if pt else bf
        for i in range(len(docs)):
            s, e = off[i], off[i + 1]; x = h[s:e][None]; gd = [q[s:e].float() for q in g]
            with qlinear.device_context(DEV):
                if todo:
                    with torch.no_grad():
                        kw = net.kw(x); put(ly, bf); mid = x + mixer(ly, net.ad, x, kw); ref = (mid + ly.mlp(ly.post_attention_layernorm(mid)))[0].float(); last = None
                        for n in order:
                            put(ly, mods[n])
                            if mk[n] != last: mq = x + mixer(ly, net.ad, x, kw); last = mk[n]
                            d = (mq + ly.mlp(ly.post_attention_layernorm(mq)))[0].float() - ref; D2[n][s:e] = (d * d).sum(1)
                            for c in range(len(cols)): S[n][c, s:e] = (gd[c] * d).sum(1)
                if L:
                    put(ly, pmods); xl = x.detach().requires_grad_(True); y = ly(xl, **net.kw(xl))
                    for c in range(len(cols)): g2[c][s:e] = torch.autograd.grad(y, xl, g[c][s:e][None], retain_graph=c + 1 < len(cols))[0][0]
        for n in todo:
            os.makedirs(f"{a.out}/{n}", exist_ok=True); p = f(n, L); np.savez(p + ".part.npz", s=S[n].cpu().numpy(), d2=D2[n].cpu().numpy()); os.replace(p + ".part.npz", p)
        g = g2; del ly, h, mods, cache, S, D2, pmods; torch.cuda.empty_cache()
        if L % 8 == 0 or L == L1 - 1: print(f"layer {L}: {len(todo)} levels {time.time() - t0:.1f}s, total {time.time() - t00:.0f}s", flush=True)
    for L in range(NL):
        for c in cols:
            if os.path.exists(f"{W}/g{L:02d}_{c}.npy"): os.remove(f"{W}/g{L:02d}_{c}.npy")
    print(f"done {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__": main()
