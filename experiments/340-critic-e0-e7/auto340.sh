#!/bin/bash
# auto340.sh (box2; setsid nohup) -- every 5 min until every W340 read is done (or 10 h): rerun ana340.py (-> /data/q27/w340/ana.{json,md}); once E2's F2-CX A + LC-A reads
# are in, queue one F2-XC A read for each E2 winner and its full arm (ana340's "e2.winners"; critic: "Winners get one F2-XC A confirm"), after W340-E2-E-stk-a05.
Q=/data/q27; C=$Q/w340/code/experiments/340-critic-e0-e7; PY=$Q/venv/bin/python; t0=$(date +%s)
declare -A LV=([out44-full]=$Q/w316/runs/out44/lv/trunk [stk-full]=$Q/w323/runs/S-down44-up44/lv/trunk)
while [ $(( $(date +%s) - t0 )) -lt 36000 ]; do
  $PY $C/ana340.py > $Q/w340/logs/ana.log 2>&1
  e2done=1; for t in W340-E2-E-out44-full W340-E2-E-out44-rank1 W340-E2-E-out44-rank16 W340-E2-E-out44-a05 W340-E2-E-stk-full W340-E2-E-stk-rank16 W340-E2-E-stk-a05; do
    [ -e $Q/w323/queue/$t.done ] || e2done=0; done
  if [ $e2done = 1 ] && [ ! -e $Q/w340/E2XC.queued ]; then
    : > $Q/w340/e2xc-lines.txt
    for w in $($PY -c "import json;print(' '.join(json.load(open('$Q/w340/ana.json'))['e2']['winners']))"); do
      lv=${LV[$w]:-$Q/w340/e2/$w/lv/trunk}
      printf 'W340-E2-XC-%s\t@mem=35 $PY %s/ev340.py %s --level %s --sets f2xcA --card $CARD\n' $w $C $w $lv >> $Q/w340/e2xc-lines.txt
    done
    [ -s $Q/w340/e2xc-lines.txt ] && bash $C/qedit340.sh after W340-E2-E-stk-a05 $Q/w340/e2xc-lines.txt
    echo "$(date -u +%T) E2 winners queued: $(cut -f1 $Q/w340/e2xc-lines.txt | tr '\n' ' ')" > $Q/w340/E2XC.queued
  fi
  left=$(grep -o "^W340-[^	]*-E-[^	]*\|^W340-E2-XC-[^	]*" $Q/w323/queue.txt | while read t; do [ -e $Q/w323/queue/$t.done ] || [ -e $Q/w323/queue/$t.fail ] || echo $t; done | wc -l)
  [ "$left" = 0 ] && { echo "$(date -u +%T) all W340 reads done" >> $Q/w340/logs/auto.log; break; }
  sleep 300
done
