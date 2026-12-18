"""w409: tensor-level compare of two extracted trunk levels (python3 -I cmp_trunks409.py TRUNK_A TRUNK_B): counts identical tensors and the differing ones by kind (suh / svh / trellis, gate_up or other)."""
import glob, os, json, sys, collections
from safetensors import safe_open
import numpy as np
A, B = sys.argv[1], sys.argv[2]
diff = collections.Counter(); same = 0; changed = []
for p in sorted(glob.glob(B + "/q-L*.safetensors")):
    q = os.path.join(A, os.path.basename(p))
    with safe_open(p, "np") as fb, safe_open(q, "np") as fa:
        assert set(fa.keys()) == set(fb.keys()), p
        for k in fb.keys():
            a, b = fa.get_tensor(k), fb.get_tensor(k)
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                diff[k.split(".")[-1] + "|" + ("gate_up" if "gate_proj" in k or "up_proj" in k else "other")] += 1; changed.append(k)
            else: same += 1
print("identical tensors", same, "differing", dict(diff))
print("differing outside gate/up:", [k for k in changed if "gate_proj" not in k and "up_proj" not in k][:5])
print("sample", changed[:4])
