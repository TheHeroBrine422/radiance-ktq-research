#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs316.py > jobs.txt (w316) -- the sched316.py job file: TAG<TAB>command per job, file order = priority. Per arm: T (train, 2 at a time by `@slot=train:2`, host RAM ~40 GB each), D (dense-end
read), R (re-encode; gate / up: jobs only -> plain level), [S: the swj pass over both gate / up arms, A: their assembly], E (re-encoded read); E-base (the shipped level) and down44's reads (w306's
re-encoded arm) first. Every read waits for the goldens' half-A index files (halfidx316.py, after w314's goldens are done)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
import fam316
E = "$PY $CODE/experiments/316-ftr-family"
SMOKE_RQ = ("SMOKE-rq-gate12\t@needs=/data/q27/w316/queue/SMOKE-gate12.done @mem=12 " + E + "/requant316.py gate12 --level-in $LEVEL0/trunk --level-out $W/smoke/rq-gate12/lv/trunk --work $W/smoke/rq-gate12 "
            "--params $W/smoke/gate12/ckptfake/params.pt --card $CARD; cd $W && export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib && unset ROCR_VISIBLE_DEVICES && "
            "$PY -m rxq.swjfit $MODEL $W/meta/swj27-qad $W/smoke/swj-plan --src gate12=$W/smoke/rq-gate12/lv-plain:level --scratch $W/smoke/swj-scr --fused --no-cache --numerics bf16 --plan-only")
HALVES = "/data/q27/w316/halves/cxA.json,/data/q27/w316/halves/xcA.json"
GOLD = "/data/q27/pools314/cx/golden/.done,/data/q27/pools314/xc/golden/.done"
L = []
SMOKE = "/data/q27/w316/queue/SMOKE-gate12.done"      # the first trainer smoke (26 steps of gate12: loss falling, fixed-eval at step 25 finite, peak memory); the arms wait for it
L.append(f"SMOKE-gate12\t@mem=40 {E}/probe316.py gate12 --runs /data/q27/w316/smoke --max-steps 26 --card $CARD --extra \"--save-every 25\"")
L.append(f"HALF-IDX\t@cpu @needs={GOLD} $PY $CODE/experiments/316-ftr-family/halfidx316.py cx xc")
L.append(f"E-base\t@needs={HALVES} @mem=35 {E}/ev316.py base base --card $CARD")
L.append(f"E-down44\t@needs={HALVES} @mem=35 {E}/ev316.py rq down44 --card $CARD")
L.append(f"D-down44\t@needs={HALVES} @mem=35 {E}/ev316.py dense down44 --card $CARD")
L.insert(1, SMOKE_RQ)      # smoke of the re-encode path (jobs + partner + plain level) on the smoke trainer's state, and swjfit --plan-only over its plain level
ck = lambda t: f"/data/q27/w316/runs/{t}/ckpt-2e+06"
for t in fam316.ARMS:
    if t in fam316.EXISTING: continue
    arm = fam316.arm(t); gu = arm["post"] == "swj"; swj_tags = [t_ for t_ in fam316.ARMS if fam316.arm(t_)["post"] == "swj"]
    L.append(f"T-{t}\t@needs={SMOKE} @slot=train:2 @mem=40 {E}/probe316.py {t} --card $CARD")
    L.append(f"D-{t}\t@needs={ck(t)}/.done,{HALVES} @mem=35 {E}/ev316.py dense {t} --card $CARD")
    rq = f"{E}/requant316.py {t} --level-in $LEVEL0/trunk --level-out $W/runs/{t}/lv/trunk --work $W/runs/{t}/rq --params {ck(t)}/params.pt --card $CARD"
    L.append(f"R-{t}\t@needs={ck(t)}/.done @mem=12 {rq}")
    if gu:
        if t == swj_tags[-1]: L.append("S-swj\t@needs=" + ",".join(f"/data/q27/w316/runs/{x}/rq/QDONE" for x in swj_tags) + " @mem=25 bash $CODE/experiments/316-ftr-family/swj316.sh")
        L.append(f"A-{t}\t@needs=/data/q27/w316/swj/{t}/.done @mem=12 {rq} --swj $W/swj/{t}")
    L.append(f"E-{t}\t@needs={HALVES},/data/q27/w316/runs/{t}/rq/DONE @mem=35 {E}/ev316.py rq {t} --card $CARD")
print("\n".join(L))
