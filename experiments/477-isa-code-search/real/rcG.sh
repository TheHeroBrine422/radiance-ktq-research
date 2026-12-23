#!/bin/bash
# rcG.sh (colo, 14 threads), after rcF: is the higher scale on real tensors n8's own or everyone's? mad L16 at 1.04 and 1.08 times its searched scale (all rates), pkb L20 at 1.04 and 1.10 and n8 at 1.13 at K 3 and 4. Same 10 tensors.
cd /data/work/w490/real; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RC_SKIP=ffn_down; while ! grep -q RCFDONE rcF.log; do pgrep -x rcF.sh > /dev/null || { echo FAILED rcF gone; exit 1; }; sleep 3; done
python3 - <<P
import json
d = json.load(open("iid.json")); M = "2,0,0,0,15,0,0,0/28,1,0,0,0,0,2,2,2,0,d0474b,2545f491/9,3,0,0,0,0,2,2,2,0,3f3f3f3f,0"
with open("rcG.txt", "w") as f:
    for K in ("3", "4", "2", "2.5"):
        A = [(f"m16s{s}", 16, M, s) for s in (104, 108)] + ([("n8s113", 20, "n8:2ec5c,0,0,4a138a,540e298b" + (":m" if K == "4" else ""), 113)] + [(f"pkbs{s}", 20, "pkb:932a6929:m" if K == "4" else "pkb:cd521f53", s) for s in (104, 110)] if K in "34" else [])
        for n, L, p, s in A: f.write(f"{K}\t{n}\t{L}\t{p}\n"); d[f"{K}|{n}"] = d[f"{K}|mad16"] / (s / 100)
json.dump(d, open("iid.json", "w"))
P
source /data/work/w278/env.sh; export S2_TB=1; nice -n 2 python3 rc490r.py run 3,4,2,2.5 14 runs/G rcG.txt 12; echo RCGDONE
