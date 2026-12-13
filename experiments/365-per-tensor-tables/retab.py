#!/usr/bin/env python3
"""retab.py TABDIR.. -- rewrite each tabs/*.t1.npz (made by a b pass, which refits the global table) with the fixed-step int8 rounding from its raw sums
(cnt, wsum, xw): the first run365 version regridded to max-abs (q = round(127 v / max), new step), which re-rounds every entry onto a grid offset from the
input's. Keeps the raw sums; old files are kept as <name>.regrid."""
import glob, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tab365
for d in sys.argv[1:]:
    for p in sorted(glob.glob(f"{d}/*.t1.npz")):
        z = dict(np.load(p))
        if os.path.exists(p + ".regrid"):
            if "valf" not in z:                                                     # t1 from the first retab: add the float refit values
                v_old = tab365.values(z["q8_in"], z["step_in"]); v_new, _ = tab365.refit(v_old, z["wsum"], z["xw"], z["cnt"])
                z["valf"] = v_new; np.savez(p + ".part.npz", **z); os.replace(p + ".part.npz", p); print(p, "valf added")
            continue
        v_old = tab365.values(z["q8_in"], z["step_in"])
        v_new, unused = tab365.refit(v_old, z["wsum"], z["xw"], z["cnt"])
        q8, step = tab365.quantize_fixed_step(v_new, float(z["step_in"]))
        info = json.loads(str(z["info"])); v_q = tab365.values(q8, step)
        info.update(unused_entries=unused, sd_new=float(v_q[tab365.IDX].std()), float_refit_change=tab365.entry_change(v_old, v_new, z["cnt"]), int8_change=tab365.entry_change(v_old, v_q, z["cnt"]), retab="fixed-step")
        shutil.copy(p, p + ".regrid")
        z.update(valf=v_new, q8=q8, step=np.float64(step), info=np.array(json.dumps(info)))
        np.savez(p + ".part.npz", **z); os.replace(p + ".part.npz", p)
        print(p, "int8 rms change", round(info["int8_change"]["rms_entries"], 5), "float", round(info["float_refit_change"]["rms_entries"], 5))
