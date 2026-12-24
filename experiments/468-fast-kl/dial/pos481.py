#!/usr/bin/env python3
"""pos481.py ARMS.json DOCS.jsonl[,..] OUTDIR (box2, one card): real KL of 2B maps per scored position on small tool-call sets.  Teacher and student as in dial2b.py / w480's reader (vjp Model, bf16 activations, cache-free whole documents); the student is built once, an arm swaps tensors.
ARMS [{"name", "src": {tensor key: level directory}}]; OUTDIR/<arm>.npz: kl f32 [positions], same (student top-1 = teacher top-1), lt / ls = log-probability of the document's token (teacher, student); OUTDIR/index.npz: doc, pos (of the predicted token), teacher top-1.  Finished arms are skipped (restartable)."""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.environ.get("KTQAR_VJP", "/data/w400/vjp"))
from ktquant_vjp import levels, qlinear  # noqa: E402
from ktquant_vjp.model import Model  # noqa: E402
from store481 import forward  # noqa: E402
W = "/hero/q27/w480/levels"; dev = torch.device("cuda:0"); t0 = time.time(); BUDGET = float(os.environ.get("BUDGET", 1200))


@torch.no_grad()
def main():
    arms = json.load(open(sys.argv[1])); docs = [json.loads(l) for f in sys.argv[2].split(",") for l in open(f)]; out = sys.argv[3]; os.makedirs(out, exist_ok=True); todo = [a for a in arms if not os.path.exists(f"{out}/{a['name']}.npz")]
    if not todo: print("nothing to do"); return
    R = Model("/data/w436/model", [dev], shift_conv=True, log=lambda *x: None); P = Model("/data/w436/model", [dev], level_dir=f"{W}/K2.5", shift_conv=True, log=lambda *x: None); keys = sorted(P.qlin); assert len(keys) == 150; cur = {k: f"{W}/K2.5" for k in keys}; L = {}
    J = [torch.from_numpy(np.nonzero(np.asarray(d["gen"], bool)[1:])[0]).to(dev) for d in docs]; ids = [np.asarray(d["tokens"], np.int64) for d in docs]; Y = [torch.from_numpy(x).to(dev)[j + 1] for x, j in zip(ids, J)]
    def head(h, y, s=None):                                    # full-vocabulary tables exist for 192 rows at a time only.  -> per row: teacher top-1, its log-probability of y; with student states s: + KL, same top-1, the student's log-probability of y
        o = []
        for c in range(0, len(h), 192):
            r = torch.log_softmax(R.logits(h[c:c + 192]), -1); t = r.argmax(-1); v = [t, r.gather(1, y[c:c + 192, None])[:, 0]]
            if s is not None: q = torch.log_softmax(P.logits(s[c:c + 192]), -1); v += [(r.exp() * (r - q)).sum(1), q.argmax(-1) == t, q.gather(1, y[c:c + 192, None])[:, 0]]
            o.append(v)
        return [torch.cat(z) for z in zip(*o)]
    for n in sorted({max(range(len(ids)), key=lambda i: len(ids[i])), max(range(len(ids)), key=lambda i: len(J[i]))}): kl = head(forward(R, ids[n], False)[1][J[n]], Y[n], forward(P, ids[n], False)[1][J[n]])[2]; print(f"probe: document {n}, {len(ids[n])} tokens, {len(J[n])} scored, KL {float(kl.double().sum()):.3f}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    H = [forward(R, x, False)[1][j].clone() for x, j in zip(ids, J)]; top, lt = zip(*(head(h, y) for h, y in zip(H, Y))); ltr = torch.cat(lt).float().cpu().numpy()
    np.savez(f"{out}/index.npz", doc=np.concatenate([np.full(len(j), i) for i, j in enumerate(J)]), pos=torch.cat([j + 1 for j in J]).cpu().numpy(), top=torch.cat(top).cpu().numpy(), id=np.array([str(d["doc"]) for d in docs]), part=np.array([d["part"] for d in docs]), source=np.array([d["source"] for d in docs]))
    print(f"teacher done, {sum(len(j) for j in J)} positions, {time.time() - t0:.0f}s", flush=True)
    for a in todo:
        if time.time() - t0 > BUDGET: print("budget used"); sys.exit(75)
        assert set(a["src"]) == set(keys); n = 0
        for k in keys:
            d = a["src"][k]
            if d == cur[k]: continue
            if d not in L: L[d] = levels.Level(d, "cpu")
            q = qlinear.QLinear(k, L[d].raw(k), L[d].codebook, L[d].table_on(dev), dev); q.to(dev); i, sub = k.split("layers.")[1].split(".", 1); p, nm = sub.rsplit(".", 1); setattr(P.layers[int(i)].get_submodule(p), nm, q); cur[k] = d; n += 1
        kl, same, ls = [], [], []
        for x, j, h, y in zip(ids, J, H, Y): v = head(h, y, forward(P, x, False)[1][j]); kl.append(v[2]); same.append(v[3]); ls.append(v[4])
        p = f"{out}/{a['name']}.npz"; np.savez(p + ".part.npz", kl=torch.cat(kl).float().cpu().numpy(), same=torch.cat(same).cpu().numpy(), lt=ltr, ls=torch.cat(ls).float().cpu().numpy()); os.replace(p + ".part.npz", p); print(a["name"], n, "tensors swapped, KL", float(torch.cat(kl).double().sum()), f"{time.time() - t0:.0f}s", flush=True)
    print("done", f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


main()
