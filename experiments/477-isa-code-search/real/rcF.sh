#!/bin/bash
# rcF.sh (colo, 14 threads): which scale the tagged n8 codes want on real tensors (LDLQ, exact search, L20 rings of 8), in w494's parameter: code_scale = the factor on (mad L16's scale on the tensor x the code's rms); the scale multiplies the weights, so more = a smaller step.
# 10 tensors (the two large ffn_down left out), code_scale 1.00, 1.04, 1.08; runs/C and runs/E hold a fourth point (the i.i.d. ratio)
cd /data/work/w490/real; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RC_SKIP=ffn_down; cp iid.json iid.keep.json
python3 - <<P
import json
d = json.load(open("iid.json")); C = {"2": "a72b2,0,0,43aff1,91e48c5", "2.5": "bccaf,0,0,3635a1,603acc17", "3": "2ec5c,0,0,4a138a,540e298b", "4": "2ec5c,0,0,4a138a,540e298b:m"}
with open("rcF.txt", "w") as f:
    for K, c in C.items():
        for s in (100, 104, 108): f.write(f"{K}\tn8s{s}\t20\tn8:{c}\n"); d[f"{K}|n8s{s}"] = d[f"{K}|mad16"] / (s / 100)
json.dump(d, open("iid.json", "w"))
P
source /data/work/w278/env.sh; export S2_TB=1; nice -n 2 python3 rc490r.py run 2,2.5,3,4 14 runs/F rcF.txt 12; echo RCFDONE
