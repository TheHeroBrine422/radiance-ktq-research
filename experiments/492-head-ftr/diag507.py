#!/usr/bin/env python3
"""diag507.py N OUT.json (box2, CPU) -- why ftr507's top-512 loss reads 1.3 % under the exact KL (check507 1.1).  N random rows of w476's judge
slice (2.50 student states, bf16 head).  Per row: E = exact KL (teacher logits from the stored teacher states, full vocabulary); S = the same
teacher lumped to its own top-512 + one tail bucket (the loss's form: isolates the lumping); G = the loss as trained (golden top-512 + tail);
M = KL(golden || stored teacher) in the lumped form (do the two teachers agree?); top-1 agreement; tail mass of both teachers."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, "/hero/q27/w507/code"); torch.set_num_threads(16)
from data507 import load, V, D
N, OUT = int(sys.argv[1]), sys.argv[2]; t0 = time.time()
from safetensors import safe_open
CK = "/data/q27/models/qwen38-27b-bf16"; f = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
with safe_open(f"{CK}/{f}", "pt") as h: W = h.get_tensor("lm_head.weight").float()
st = load("w476:judge:250@old"); te = load("w476:judge:t@old"); ix = np.sort(np.random.default_rng(5).choice(len(st), N, replace=False))
def lumped(lp_t_top, tid, pt, lq):
    """KL of the lumped form: teacher top ids tid with log-probs lp_t_top and tail pt; student log-probs lq [n, V]"""
    p = lp_t_top.exp(); S = p.sum(1) + pt; lqh = lq.gather(1, tid); m = torch.ones_like(lq, dtype=torch.bool).scatter_(1, tid, False)
    lqt = torch.logsumexp(lq.masked_fill(~m, float("-inf")), -1); A = (p * (lp_t_top - lqh)).sum(1) + torch.where(pt > 0, pt * (torch.log(pt.clamp_min(1e-30)) - lqt), torch.zeros_like(pt))
    return A / S - torch.log(S)
R = {k: [] for k in "ESGM"}; R.update(top1=[], pt_gold=[], pt_teach=[], doc=[])
for a in range(0, N, 128):
    j = ix[a:a + 128]; xs = st.X[torch.from_numpy(j)].float(); xt = te.X[torch.from_numpy(j)].float()
    lq = torch.log_softmax(xs @ W.T, -1); lpt = torch.log_softmax(xt @ W.T, -1); pT = lpt.exp()
    R["E"] += (pT * (lpt - lq)).sum(1).tolist()
    tv, ti = lpt.topk(512, -1); ptT = (1 - tv.exp().sum(1)).clamp_min(0); R["S"] += lumped(tv, ti, ptT, lq).tolist()
    gid = torch.from_numpy(st.tid[j]).long(); glp = torch.from_numpy(st.tlp[j]); gpt = torch.from_numpy(st.pt[j]); R["G"] += lumped(glp, gid, gpt, lq).tolist()
    R["M"] += lumped(glp, gid, gpt, lpt).tolist(); R["top1"] += (gid[:, 0] == ti[:, 0]).tolist(); R["pt_gold"] += gpt.tolist(); R["pt_teach"] += ptT.tolist(); R["doc"] += st.doc[j].tolist()
    print(a, f"{time.time() - t0:.0f} s", flush=True)
A = {k: np.array(v, np.float64) for k, v in R.items()}; E = A["E"]
o = dict(N=N, mean={k: float(A[k].mean()) for k in "ESGM"}, ratio_to_E={k: float(A[k].mean() / E.mean()) for k in "SG"}, top1_agree=float(A["top1"].mean()),
         pt_gold_mean=float(A["pt_gold"].mean()), pt_teach_mean=float(A["pt_teach"].mean()), corr_EG=float(np.corrcoef(E, A["G"])[0, 1]), corr_ES=float(np.corrcoef(E, A["S"])[0, 1]))
d = E - A["G"]; w = np.argsort(-np.abs(d))[:20]; o["worst"] = [dict(row=int(ix[i]), doc=int(A["doc"][i]), E=E[i], S=A["S"][i], G=A["G"][i], M=A["M"][i], top1=bool(A["top1"][i]), pt_gold=A["pt_gold"][i], pt_teach=A["pt_teach"][i]) for i in w]
o["share_of_gap_from"] = dict(lumping=float((E - A["S"]).sum() / d.sum()), teacher=float((A["S"] - A["G"]).sum() / d.sum()))
mk = A["M"] > 0.05; o["rows_teachers_disagree_M_gt_0.05"] = dict(frac=float(mk.mean()), gap_share=float(d[mk].sum() / d.sum()))
json.dump(o, open(OUT, "w"), indent=1); print(json.dumps({k: v for k, v in o.items() if k != "worst"}, indent=1)); [print(x) for x in o["worst"][:8]]
