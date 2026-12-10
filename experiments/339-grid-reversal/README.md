# 339-grid-reversal (w339, INDEX #325): why w326's sliding-grid round 2 reversed round 1

Report: `rad-local/workers/out/w339.md` (lead-side). Runs on box2; code deployed with `./sync339.sh` to `/data/q27/w339/code`.

| step | command (box2, `/data/q27/w339`) |
|---|---|
| state audit (CPU) | `python code/audit339.py /data/q27/w326/pass1 > logs/audit.json` |
| swap levels | `python code/mklevel339.py lv/NAME --base TRUNK --src /data/q27/w326/pass1/r02/lv/trunk --tags T1,..` |
| dense --init | `python code/mkparams339.py params/r02-dense.pt /data/q27/w326/pass1/r02` |
| reads (queue, GPU) | `python code/ev339.py NAME --level TRUNK [--tags .. --init P.pt] [--sets cxA,xcA,f2cxA,f2xcA,lcA] --card $CARD` |
| spike docs (CPU) | `python code/stepdocs339.py logs/stepdocs-1001.json 1001 11,26,27,28,33` |
| LR rerun (queue, GPU) | `python code/lr339.py NAME --lr X [--lc] --card $CARD` (probes: `--max-steps N [--round 1] [--drop out0]`) |
| comparisons | `bash code/post339.sh; cat logs/final-cmp.txt` (or `python code/cmp339.py REF:ARM ..`) |

Data: half A only (F-CX / F-XC / F2-CX / F2-XC / LC-A); calib reads only of training-pool docs (spike docs, public sources). `raw/` = w326 pass1 trainer logs,
`out/` = audit / step-doc map / comparison JSONs, `reads/` = spike-doc per-document sums.
