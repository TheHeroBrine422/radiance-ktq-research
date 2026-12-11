# item 7 pre-registration (w346, written 12-11 before any solve is run)

Question: does #313's f2s knapsack (keptn's `proxy_err_2s`, w327's prices / menu / floors / budget) land near the shipped 2.50 pick once the prices carry (a) the measured
depth compounding of kfit3 (fit129c: kappa_l, P_l = P_{l-1}(1 + kappa_l X_l) + X_l) and (b) #118's family factors? CPU only.

Inputs (all existing): w327's `knap327.py` inputs (w309 K2 / 2.5 / 3 f2s logs, map214-2.50 shipped rates, floors = 16 full-attention layers + layers 0 / 63 at >= shipped - 0.25,
menu K 1.25..4.5 in 1/8, budget = shipped trunk bits), w327's F-norm / F-nonorm picks, fit129c.out.json (q, c0, kappa(65), per-tensor s and eb), menu129.json.gz (ladder errors).
Variants (fixed now):
  B-lit  price(u, K) = G_l * fam_u(K) * sum_keys f2s(key, K), with G_l = dP_final/dX_l of the kfit3 recursion (backward pass, as `grad_X` of tools/search/v3/fit.py) at the
         X_l of the SHIPPED assignment; fam = #118's per-family offsets attn_k 0.73, attn_v 0.81, attn_qg 0.92, others 1 (the swj gate / up factor 0.891 / 0.947 is NOT applied: #118 says knap5 read pre-swj proxies and "none needed now"; the quantizer's logged f2s is already of the swj'd path -- amended before any solve was run).
         G is recomputed from the new pick's X and the solve repeated until the pick is stable (<= 6 rounds).
  A-mod  the fitted kfit3 cost per unit with the error replaced by f2s * R_u (R_u = geometric mean over K 2 / 2.5 / 3 of the menu error / f2s of the unit): cost = s_w eb_w (e/eb_w)^q,
         plus the same compounding (same iteration). This is the model's own allocation with f2s as the error source (a diagnostic: it does not use the per-tensor
         sensitivities s_w of the ladder levels otherwise, but it does use the fitted s_w, so it is expected to land near the searched shipped pick).
Retro check of the model: predicted KL ratio (model units, e = f2s * R_u) of w327's F-nonorm and F-norm picks vs the shipped pick; measured (#313) 1.268 / 1.263.
Distances: D(a, b) = 0.5 * sum_u numel_u |K_a(u) - K_b(u)| / B* (share of the trunk bits that sit at a different K); per family and per depth block of 16 layers: mean K shift.
Rule for proposing a read of a variant X (all three):
  (i)   the model reproduces #313: predicted KL ratio of F-nonorm >= 1.10 (else the model cannot see the failure, and no variant of it is trusted);
  (ii)  D(X, shipped) <= 0.5 * D(F-nonorm, shipped)  ("near shipped");
  (iii) predicted KL ratio of X vs shipped <= 0.99 (a read is only worth it if the model sees a gain).
A variant that fails (iii) but passes (i)-(ii) is reported as "near shipped, no predicted gain: no read". A variant that is between (D(X, F-nonorm) + D(X, shipped) <= 1.1 D(F-nonorm, shipped)) is reported as "between", no read unless (iii).
Not done: any card read. Labels: pass / null / negative by the rule; the whole item is a proposal-level result (a model on the model's own fit data).
