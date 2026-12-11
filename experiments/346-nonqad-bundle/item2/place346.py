#!/usr/bin/env python3
"""place346.py (w346 item 2b, CPU) -- placement x quality frontier for per-expert K tied to expert placement (hot experts on the card at higher K, cold experts in host RAM at lower K).
Usage model of w333 (docs/design/ktq-v2-moe-kernels.md section 3): proxy error Q = sum_e u_e 4^-K_e, u_e = p_e * s_e (p = P(a token routes to e), s = per-expert sensitivity
(1 = pure usage; or the measured router-weight^2 x output-energy share of item 2a)); bytes of an expert b(K) = Pe * K / 8.
Decode time of one step at batch B: t = t_dense + sum_{e on card} q_e b_e / BWc + sum_{e in host} q_e b_e / BWl,  q_e = 1 - (1 - p_e)^B (each distinct expert read once a step),
host experts read in place across the link (radiance expert_tiered: pool-only experts are read by the routed GEMMs), no overlap (conservative; the sum is an upper bound).
Policies at equal TOTAL file bytes (mean K = Kbar), equal card bytes V (fraction f of the file):
  U   one K everywhere, the n most-used experts on the card (n = V / b(K));
  H2  hot experts on the card at K_h, cold in host at K_c (K_c fixed by the byte total);
  H3  two card buckets (K_h > K_m) + host bucket K_c.
Usage: place346.py MODEL OUT.json     MODEL = ds41 | qwen"""
import json, sys
import numpy as np

MODEL, OUT = sys.argv[1], sys.argv[2]
HW = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
BWc = HW.get("card_GBps", 480.0) * 1e9           # effective card read bandwidth (R9700 / 9070 XT: 640 GB/s peak, dense ktqi 70-80 %)
BWl = HW.get("link_GBps", 24.0) * 1e9            # effective bandwidth of routed-GEMM reads of host memory across the link (bw346.hip: dad1 56 GB/s PCIe 5.0, box2 27 GB/s)
ALU0 = HW.get("alu_us_k2", 0.0) * 1e-6          # measured routed-GEMV time of one live expert (gate_up + down) at K = 2, any M (item 2c); 0 = pure bandwidth model
ALU1 = HW.get("alu_us_per_bit", 0.0) * 1e-6      # ... and its slope per bit of K (Qwen-shape experts: 3.1 us, ~0 up to K3.5; DS4.1-F-shape: 24 us, +2.35 us / bit)
FLOOR = HW.get("expert_floor_us", 0.0) * 1e-6    # per live card-resident expert: time floor of the routed GEMV pair (item 2c: Qwen-shape experts ~3.0 us a live expert, flat in K up to 3.5), 0 = pure bandwidth
if MODEL == "ds41":
    c = json.load(open("/workspace/ds41/pipeline/data/routing/counts.json")); P = np.array(c["counts"], float) / c["tokens"]
    S = np.ones_like(P); Pe = 3 * 5120 * 2304; T_dense = 8.5e9 / 4.0     # TP4: the trunk's 8.5 GB bytes read a token, split over 4 cards (aggregate bandwidths below x 4)
    scale = 4.0; label = "DS4.1-F (40 x 384 experts, top-6, 4 cards: bandwidths x4)"
else:
    z = np.load("/workspace/forks/radiance-ktq-research-w346/data/w346/item2/stats-qwen35moe-L4.npz"); n = z["n"].sum(0); Ew = z["Ew"].sum(0)    # [L, E]
    ntok = float(z["ntok"].sum()); P1 = n / ntok; S1 = (Ew / np.maximum(n, 1)); S1 = S1 / S1[n > 0].mean()
    P = np.tile(P1, (10, 1)); S = np.tile(S1, (10, 1)) if "--sens" in sys.argv else np.ones_like(P)
    Pe = 3 * 2048 * 512; T_dense = 1.5e9; scale = 1.0; label = "Qwen3.5/4-35B-A3B geometry (40 x 256, top-8; routing of the first 4 layers tiled x10)"
BWc *= scale; BWl *= scale
p = P.ravel(); s = S.ravel(); order = np.argsort(-p); p = p[order]; s = s[order]; N = len(p); u = p * s
b = lambda K: Pe * K / 8.0
cum = lambda x: np.concatenate([[0.0], np.cumsum(x)])
def run(B, Kbar, f):
    """card bytes V = f * (file bytes at Kbar); U = uniform Kbar. Free policies: H2 (K_h on the card, K_c in host) and H3, any (K_h, K_c) on the 1/8 grid; the file bytes of each are reported
    and the comparisons are made (a) with no cap on host bytes and (b) capped at U's file bytes."""
    q = 1 - (1 - p) ** B; cq = cum(q); Vb = f * N * b(Kbar); tot = N * b(Kbar)
    def evalpol(buckets):
        i = 0; t = T_dense / BWc; Q = 0.0; card_b = 0.0; tot_b = 0.0
        for cnt, K, where in buckets:
            j = i + cnt; qs = cq[j] - cq[i]; bb = b(K) * qs
            if ALU0 > 0:     # measured GEMV model: a card expert costs ALU0 + ALU1 (K - 2) per distinct expert a step (bytes are not the bound); a host expert reads at the link, overlapped with that ALU time
                alu = (ALU0 + ALU1 * (K - 2.0)) * qs / scale
                t += alu if where == "card" else max(alu, bb / BWl)
            elif where == "card" and FLOOR > 0: t += max(bb / BWc, FLOOR * qs)
            else: t += bb / (BWc if where == "card" else BWl)
            Q += u[i:j].sum() * 4.0 ** (-K); tot_b += b(K) * cnt
            if where == "card": card_b += b(K) * cnt
            i = j
        return {"t_ms": 1e3 * t, "tok_s": B / t, "Q": Q, "card_GB": card_b / 1e9, "file_GB": tot_b / 1e9}
    Ks = np.arange(1.0, 8.01, 0.125); res = {}
    ncard = min(N, int(Vb // b(Kbar))); res["U"] = {**evalpol([(ncard, Kbar, "card"), (N - ncard, Kbar, "host")]), "K": Kbar, "n_card": ncard}
    uni = []
    for K in Ks:
        n = min(N, int(Vb // b(K))); uni.append({**evalpol([(n, K, "card")] + ([(N - n, K, "host")] if n < N else [])), "K": float(K), "n_card": n})
    res["Ucurve"] = uni
    h2 = []
    for Kh in Ks:
        n = min(N, int(Vb // b(Kh)))
        if n >= N: continue
        for Kc in Ks:
            h2.append({**evalpol([(n, Kh, "card"), (N - n, Kc, "host")]), "Kh": float(Kh), "Kc": float(Kc), "n_card": n})
    res["H2"] = h2
    h3 = []
    for Kh in Ks[::2]:
        for Km in Ks[::2]:
            if not (Kh > Km): continue
            for fh in (0.1, 0.25):
                n1 = int(fh * Vb // b(Kh)); n2 = int((Vb - n1 * b(Kh)) // b(Km))
                if n1 + n2 >= N or n1 < 1: continue
                for Kc in Ks[::2]:
                    h3.append({**evalpol([(n1, Kh, "card"), (n2, Km, "card"), (N - n1 - n2, Kc, "host")]), "Kh": float(Kh), "Km": float(Km), "Kc": float(Kc), "n1": n1, "n2": n2})
    res["H3"] = h3
    return res
def pareto(rows):
    rows = sorted(rows, key=lambda r: (r["t_ms"], r["Q"])); out = []; qb = 1e99
    for r in rows:
        if r["Q"] < qb - 1e-15: out.append(r); qb = r["Q"]
    return out
out = {"model": label, "BWc_GBps": BWc / 1e9, "BWl_GBps": BWl / 1e9, "N_experts": N, "Pe": Pe, "T_dense_ms": 1e3 * T_dense / BWc, "cases": []}
print(label, f"N={N} card {BWc/1e9:.0f} GB/s link {BWl/1e9:.0f} GB/s")
def best(lst, key, ok):
    c = [x for x in lst if ok(x)]
    return min(c, key=key) if c else None
for Kbar in (2.0, 3.0, 4.0):
    for f in (0.25, 0.4, 0.6, 0.8, 1.0):
        for B in (1, 4, 8):
            r = run(B, Kbar, f); U = r["U"]; pol = {"H2": r["H2"], "H3": r["H3"], "H2+H3": r["H2"] + r["H3"]}
            row = {"Kbar": Kbar, "f_card": f, "B": B, "U": U}
            for nm, lst in pol.items():
                for cap, capf in (("nocap", lambda x: True), ("eqbytes", lambda x: x["file_GB"] <= U["file_GB"] * 1.0005)):
                    row[f"{nm}_{cap}_eq_t"] = best(lst, lambda x: x["Q"], lambda x: x["t_ms"] <= U["t_ms"] * 1.0005 and capf(x))
                    row[f"{nm}_{cap}_eq_Q"] = best(lst, lambda x: x["t_ms"], lambda x: x["Q"] <= U["Q"] * 1.0005 and capf(x))
            # uniform curve comparison point: U at other K with the same card bytes (what a user could pick instead)
            row["Ucurve"] = [{k: round(v, 5) if isinstance(v, float) else v for k, v in x.items()} for x in r["Ucurve"][::4]]
            # VRAM at equal (t, Q): the smallest card fraction f2 < f at which a free H2 / H3 policy (file bytes <= U's) matches U(f)'s time and proxy error
            if f < 1.0 and B == 1 and f >= 0.4:
                found = None
                fails = 0
                for f2 in np.arange(f - 0.01, 0.14, -0.01):
                    r2 = run(B, Kbar, f2)
                    ok = [x for x in r2["H2"] + r2["H3"] if x["t_ms"] <= U["t_ms"] * 1.0005 and x["Q"] <= U["Q"] * 1.0005 and x["file_GB"] <= U["file_GB"] * 1.0005]
                    if ok: found = (float(f2), min(ok, key=lambda x: x["card_GB"])); fails = 0
                    else:
                        fails += 1
                        if fails >= 4: break
                row["vram_at_equal_tQ"] = None if found is None else {"f_card": found[0], "saving_pct": 100 * (1 - found[0] / f), "policy": {k: v for k, v in found[1].items()}}
            out["cases"].append(row)
            if B == 1 and f in (0.4, 0.6, 1.0):
                def g(x, k): return "-" if x is None else (f"{x['Q'] / U['Q']:.3f}" if k == "Q" else f"{x['t_ms'] / U['t_ms']:.3f}")
                for nm in ("H2", "H2+H3"):
                    e = row[f"{nm}_nocap_eq_Q"]; e2 = row[f"{nm}_eqbytes_eq_Q"]
                    print(f"Kbar {Kbar} f {f} B1 {nm}: U t {U['t_ms']:.2f} ms Q {U['Q']:.3g} file {U['file_GB']:.0f} GB | eq-t Q x{g(row[nm + '_nocap_eq_t'], 'Q')} (eq-bytes x{g(row[nm + '_eqbytes_eq_t'], 'Q')}) "
                          f"| eq-Q t x{g(e, 't')} (eq-bytes x{g(e2, 't')})" + (f" [Kh {e.get('Kh')} Kc {e.get('Kc')} file {e['file_GB']:.0f} GB]" if e and 'Kc' in e else ""))
json.dump(out, open(OUT, "w"), indent=1)
