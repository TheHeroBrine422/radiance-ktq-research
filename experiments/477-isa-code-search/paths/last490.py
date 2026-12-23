#!/usr/bin/env python3
"""last490.py (thor, 38 threads): what was still missing for the tagged n8 constants at the close.
  1. L20 at 2^14, 2^15, 2^17 paths (seed 2024, w484's rings), L24 K 4 at 2^14, 2^15, 2^17.
  2. best i.i.d. scale against the number of paths (seed 556, rings 8 .. 31): n8, mad and pkb at L20, 2^14 / 2^16 / 2^18 paths, 7 scales; no pick is made from it."""
import os; os.environ.setdefault("NP", "38")
from uu490 import *
with ThreadPoolExecutor(NP) as ex:
    for K in ("2", "2.5", "3", "4"): [readuu(ex, K, 20, lm) for lm in (14, 15, 17)]
    [readuu(ex, "4", 24, lm) for lm in (14, 15, 17)]; say("LAST PATHS DONE")
    os.makedirs("sc", exist_ok=True); R = [.92, .95, .98, 1., 1.02, 1.05, 1.08]
    PK = {"2": "9b267725", "2.5": "cd521f53", "3": "9b267725", "4": "932a6929"}
    for lm in (14, 16, 18):
        for K in ("2", "2.5", "3", "4"):
            P = json.load(open(f"pick.UU20.K{K}.json")); m = " mask=1" if K == "4" else ""
            for a, (b, x) in {"n8": ("n8", f"n8={P['pick']}{m}"), "mad": ("mad", "MA=d0474b"), "pkb": ("13", f"A={PK[K]}{m}")}.items():
                d = list(ex.map(ring, [(b, K, 20, 1 << lm, 556, 8 * r, ",".join(map(str, R)), "dd=1 " + x, f"sc/{a}.{lm}@{K}@{r}") for r in range(8, 32)])); y = np.sum(d, 0); k = min(max(int(y.argmin()), 1), len(R) - 2); c = np.polyfit(R[k - 1:k + 2], y[k - 1:k + 2], 2); u = float(-c[1] / 2 / c[0])
                say(f"scale K {K} 2^{lm} {a}: best rel {u:.4f}; loss at rel " + " ".join(f"{r}:{g(v, np.polyval(c, u)):+.4f}" for r, v in zip(R, y)))
say("LAST DONE")
