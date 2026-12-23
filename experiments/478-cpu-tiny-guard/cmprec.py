# SPDX-License-Identifier: GPL-3.0-or-later
"""cmprec.py DIR_A DIR_B [DIR_C] --K 2.5: two tool outputs (r.k<K>.{record.u32,suh.f16,svh.f16} + tool.jsonl) of one tensor:
share of tiles with the same record words, scale differences, the tool's own numbers."""
import sys, json, numpy as np
args = sys.argv[1:]; K = "2.5"
if "--K" in args: i = args.index("--K"); K = args[i + 1]; del args[i:i + 2]
def load(d):
    r = np.fromfile(f"{d}/r.k{K}.record.u32", np.uint32).reshape(-1, int(round(8 * float(K))))
    s = {n: np.fromfile(f"{d}/r.k{K}.{n}.f16", np.float16).astype(np.float64) for n in ("suh", "svh")}
    j = json.loads(open(f"{d}/tool.jsonl").readline())
    return r, s, j
L = [load(d) for d in args]
for d, (r, s, j) in zip(args, L):
    print(d, {k: j[k] for k in ("g_scale", "proxy_before_refit", "proxy_after_refit", "proxy_record", "proxy_2s", "psp_fast_plain_kept", "psp_fast_later_round")})
for i in range(1, len(L)):
    a, b = L[0], L[i]
    print(f"{args[0]} vs {args[i]}: tiles identical {np.all(a[0] == b[0], 1).mean():.4f}; words identical {(a[0] == b[0]).mean():.4f}; " +
          "; ".join(f"{n} rel rms diff {np.sqrt(np.mean((a[1][n] / b[1][n] - 1) ** 2)):.2e}" for n in ("suh", "svh")))
