#!/usr/bin/env python3
"""verdict353.py SIZE (box2, @cpu queue line; numpy only) -- real-output check + PREREG353 verdict for the LD-A f16 / f32 reads of V1 SIZE bpw (chunk 2048):
checks (1) both reads' .json + .rows exist, rows == golden rows x 16 bytes, every KL finite and >= 0, mean scored KL within [0.2, 5] x the LD-A 4.00 value 0.0073 (sanity: not an empty / wrong-model read) and
f32 vs f16 per-document sums differ in at least one document (the flag really changed the run); (2) paired HL f16 / f32 + 90 % bootstrap CI, ratio of means, docs better / worse / >= 1.5x, tail rule, position bands;
(3) verdict by the pre-registered rule: pass = HL <= 1.005; inconclusive = HL > 1.005 but CI contains 1.005; negative (real, small) = CI lower bound > 1.005.
Writes /data/q27/w353/verdict-ldA-SIZE.txt (one VERDICT line first) and appends the line to /data/q27/w353/verdicts.log. Exit 0 even for a non-pass verdict; exit 1 only if the output check fails."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/lib"); import perdoc346 as P
sz = sys.argv[1]; R = "/data/q27/w353/reads"; G = "/data/q27/pools342/ldA-sub/golden"; out = f"/data/q27/w353/verdict-ldA-{sz}.txt"
m = json.load(open(f"{G}/kld.json")); lines = []; ok = True


def fail(msg):
    global ok; ok = False; lines.append(f"CHECK FAIL: {msg}")


reads = {}
for st in ("f32", "f16"):
    base = f"{R}/v1-{sz}-ldA-{st}-c2048"
    if not (os.path.exists(base + ".json") and os.path.exists(base + ".json.rows")): fail(f"missing {base}.json(.rows)"); continue
    n = os.path.getsize(base + ".json.rows")
    if n != m["rows"] * 16: fail(f"{st}: rows file {n} bytes != {m['rows']} x 16")
    K = np.fromfile(base + ".json.rows", np.float32).reshape(-1, 4)[:, 0]
    if not np.isfinite(K).all() or (K < 0).any(): fail(f"{st}: non-finite / negative KL rows")
    d = P.perdoc(G, base + ".json.rows"); reads[st] = d; mk = sum(x["kl_sum"] for x in d) / sum(x["rows"] for x in d)
    lines.append(f"{st}: {len(d)} docs, {sum(x['rows'] for x in d):,} scored rows, mean scored KL {mk:.6f}")
    if not 0.2 * 0.0073 <= mk <= 5 * 0.0073: fail(f"{st}: mean KL {mk:.6f} outside [0.2, 5] x 0.0073 (sanity)")
if len(reads) == 2:
    if all(a["kl_sum"] == b["kl_sum"] for a, b in zip(reads["f32"], reads["f16"])): fail("f32 and f16 reads identical in every document (flag had no effect?)")
    c = P.cmp(reads["f32"], reads["f16"], f"V1 {sz} LD-A c2048"); lo, hi = c["hl_ci90"]
    verdict = "PASS" if c["hl"] <= 1.005 else ("NEGATIVE-small (real)" if lo > 1.005 else "INCONCLUSIVE (HL > 1.005, CI contains 1.005)")
    head = (f"VERDICT {time.strftime('%F %T')} V1 {sz} LD-A f16/f32 c2048: {verdict}; HL {c['hl']:.4f} [{lo:.4f}, {hi:.4f}], ratio of means {c['ratio_of_means']:.4f}, "
            f"KL {c['base_mean_kl']:.6f} -> {c['arm_mean_kl']:.6f} (abs {c['abs_change_per_row']:+.2e}/row), docs better/worse/>=1.5x {c['docs_better']}/{c['docs_worse']}/{c['docs_ge_1p5x']}, tail-rule docs {c['tail_rule_fires']}"
            + ("" if ok else "; OUTPUT CHECK FAILED"))
    lines = [head] + lines + [json.dumps(c)]
    # position bands (ratio of means, doc bootstrap) from the rows
    A = np.fromfile(f"{R}/v1-{sz}-ldA-f32-c2048.json.rows", np.float32).reshape(-1, 4)[:, 0].astype(np.float64); B = np.fromfile(f"{R}/v1-{sz}-ldA-f16-c2048.json.rows", np.float32).reshape(-1, 4)[:, 0].astype(np.float64)
    gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool); rng = np.random.default_rng(346)
    for lo_, hi_ in [(0, 2048), (2048, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9)]:
        sa, sb = [], []
        for d in m["docs"]:
            sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[sl]; pos = np.arange(len(g)) + 1 + d["score_from"]; sel = g & (pos >= lo_) & (pos < hi_)
            if sel.sum() > 0: sa.append(A[sl][sel].sum()); sb.append(B[sl][sel].sum())
        if sa:
            sa, sb = np.array(sa), np.array(sb); idx = rng.integers(0, len(sa), (3000, len(sa))); r = sb[idx].sum(1) / sa[idx].sum(1)
            lines.append(f"band {lo_}-{hi_ if hi_ < 10 ** 9 else 'end'}: docs {len(sa)} ratio of means {sb.sum() / sa.sum():.4f} [{np.percentile(r, 5):.4f}, {np.percentile(r, 95):.4f}]")
else:
    lines = [f"VERDICT {time.strftime('%F %T')} V1 {sz} LD-A: NOT AVAILABLE (reads missing); OUTPUT CHECK FAILED"] + lines
open(out, "w").write("\n".join(lines) + "\n"); open("/data/q27/w353/verdicts.log", "a").write(lines[0] + "\n"); print(lines[0]); sys.exit(0 if ok else 1)
