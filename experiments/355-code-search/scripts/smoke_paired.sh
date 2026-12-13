#!/bin/bash
# smoke_paired.sh WORKDIR -- paired per-tile D on 2,048 fresh tiles (seed 555 from 5000; not seed 777) at each arm's best scale from
# smoke_w (wide grid): mad, GF2, run1 pair, V = 2 two-word (madt), V = 2 LUT (per-rate table); then scripts/smoke_paired.py.
set -e
W=${1:-/data/work/w359}; cd $W; mkdir -p smoke_p; export OMP_NUM_THREADS=1
for n in mad gf2 v2run1 v2w2madt lut2; do for K in 2 3 4; do
  f=smoke_w/${n}_K${K}_L16.jsonl; [ -f $f ] || continue
  read code sc < <(python3 - $f <<'PY'
import json, sys, numpy as np, math
r = json.loads(open(sys.argv[1]).readline()); res = sorted(r["res"], key=lambda x: x["scale"]); s = np.array([x["scale"] for x in res]); k = np.array([x["keff"] for x in res]); i = int(np.argmax(k))
if 0 < i < len(k) - 1:
    x = np.log(s[i - 1:i + 2]); c = np.polyfit(x, k[i - 1:i + 2], 2); sc = math.exp(min(max(-c[1] / (2 * c[0]), x[0]), x[2])) if c[0] < 0 else s[i]
else: sc = s[i]
print(r["code"], f"{sc:.5f}")
PY
)
  [ -f smoke_p/${n}_K$K.jsonl ] || ./cs355 keff code="$code" K=$K nt=2048 first=5000 seed=555 scales=$sc dtile=1 out=smoke_p/${n}_K$K 2>/dev/null &
done; done; wait; echo paired done
