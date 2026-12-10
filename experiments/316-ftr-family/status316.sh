#!/bin/bash
# status316.sh -- queue state on box2 (VM): scheduler log tail, done / failed markers, trainer progress (step, train KL ema, fixed-eval), cards, RAM
/workspace/rad-local/bin/ssh-box2.sh 'cd /data/q27/w316; tail -n 8 logs/sched.log; echo; echo "done: $(ls queue/*.done 2>/dev/null | wc -l)  failed: $(ls queue/*.fail 2>/dev/null | tr "\n" " ")"; free -g | sed -n 2p
for d in runs/*/; do t=$(basename $d); [ -f $d/stdout.log ] || continue; echo "$t: $(grep -E "what.: .main" $d/stdout.log | tail -n 1 | /data/q27/venv/bin/python -c "
import sys,json
for l in sys.stdin:
    j=json.loads(l.split(\" \",1)[1]); print(\"step\", j[\"step\"], \"rows\", j[\"rows\"], \"ema\", round(j[\"ema\"],4), \"peak\", j[\"peak_gib\"])
")  fixed: $(tail -n 1 $d/fixed.jsonl 2>/dev/null | cut -c1-80)"; done'
