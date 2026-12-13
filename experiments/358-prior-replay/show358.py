#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""show358.py results358.json [SET] -- markdown tables of the replay (pooled recall, differences, round-halves rule)"""
import json, sys
R = json.load(open(sys.argv[1])); sets = sys.argv[2:] or list(R["sets"])
PR = ["a_M1", "b_e2", "c_f2s", "c2_M4", "d_M6", "d0_naive", "e_random", "f_search", "g_pred", "h_comb", "h2_comb+g", "j_nchanged", "j_bytes"]
fmt = lambda x: "—" if x is None or x != x else f"{x:.3f}"
ci = lambda c: "—" if not c or c[0] is None else f"[{c[0]:+.3f}, {c[1]:+.3f}]"
for s in sets:
    for g, e in R["sets"][s].items():
        v = e["label_variants"]["z<=-1"]
        print(f"\n### {s} / {g}: {e['n_moves']} moves, {e['n_batches']} batches, improving (z ≤ −1) {v['d_M6']['improving']}\n")
        print("| prior | recall@10 | recall@20 [CI] | recall@50 | first (mean pos) | median pos | gain@20 | N80 / move vs search | rec@20 − d [CI] | rec@20 − f [CI] | rec@20 − random [CI] |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for p in PR:
            r = v[p]; n80 = r["N80_sum"] / max(1, v["f_search"]["N80_sum"])
            print(f"| {p} | {fmt(r['recall@10'])} | {fmt(r['recall@20'])} {ci(r.get('recall@20_ci90'))} | {fmt(r['recall@50'])} | {r['first']:.1f} | {r['median_pos']:.1f} | {fmt(r['gain_share@20'])} | {n80:.2f} {ci(r.get('N80perMove-minus-f_ci90'))} | "
                  f"{r.get('recall@20-minus-d_M6', float('nan')):+.3f} {ci(r.get('recall@20-minus-d_M6_ci90'))} | {r.get('recall@20-minus-f_search', float('nan')):+.3f} {ci(r.get('recall@20-minus-f_search_ci90'))} | {r.get('recall@20-minus-e_random', float('nan')):+.3f} {ci(r.get('recall@20-minus-e_random_ci90'))} |")
    # rule
    e = R["sets"][s].get("all")
    if e and "round_halves" in e:
        print(f"\nround-half rule ({s}/all): recall@20 minus d_M6 / minus f_search lower CI bounds > 0 (count of 8 round-halves)\n")
        print("| prior | cells with both LB>0 | detail (round-half: recall, −d LB, −f LB) |"); print("|---|---|---|")
        for p in PR:
            if p in ("d_M6", "f_search", "e_random"): continue
            n = 0; det = []
            for k, c in e["round_halves"].items():
                x = c[p]; ok = x["minus_d_M6_ci90"][0] > 0 and x["minus_f_search_ci90"][0] > 0; n += ok
                det.append(f"{k}: {x['recall@20']:.2f}, {x['minus_d_M6_ci90'][0]:+.2f}, {x['minus_f_search_ci90'][0]:+.2f}")
            print(f"| {p} | {n} / {len(e['round_halves'])} | {'; '.join(det)} |")
