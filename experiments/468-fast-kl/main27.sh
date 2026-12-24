#!/bin/bash
# main27.sh (box2, inside take481.sh with QUEUE=card): 27B test, gradient documents part by part (PARTS), one label draw, root + swj as the point.  Restartable per layer; exit 0 = finished or card budget used, 3 = call again.
# Card seconds are added up in w27/card.sec; no new part starts beyond LIMSEC (2 card-h with the rest of the line).
W=/hero/q27/w481; cd $W; mkdir -p w27/s w27/agg; exec 8>w27/lock; flock -n 8 || exit 7; T0=$SECONDS; HOLD=1320; used() { cat w27/card.sec 2>/dev/null || echo 0; }; U0=$(used); LIMSEC=${LIMSEC:-6900}
trap 'echo $(( U0 + SECONDS - T0 )) > w27/card.sec' EXIT
if [ ! -e w27/OK ]; then                                     # first: one document, all changes, memory
  bash code/smoke27.sh > logs/smoke27.log 2>&1; rc=$?; [ $rc = 0 ] || exit 1
  python3 -c "import re,sys; g=float(re.search(r'reserved ([0-9.]+)', open('logs/smoke27.log').read())[1]); print('smoke: reserved', round(g, 1), 'GB'); sys.exit(g > 20)" || exit 1
  touch w27/OK
fi
[ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -ge 32 ] || exit 3
for p in ${PARTS:-P1 T1 P2 P3 P4 P5 P6 P7 P8}; do
  [ -e w27/agg/$p.npz ] && continue
  now=$(( U0 + SECONDS - T0 )); [ $now -ge $LIMSEC ] && { echo "card budget used ($now s)"; exit 0; }
  if [ ! -e w27/$p/rows.json ] && [ $now -ge ${LASTSTART:-5400} ]; then echo "no time for another part ($now s)"; exit 0; fi
  left=$(( HOLD - (SECONDS - T0) )); [ $left -gt 180 ] || exit 3
  python3 -W ignore code/stream481.py w27/$p --model /data/q27/models/qwen38-27b-bf16 --docs g27b/$p.jsonl --k 1 --point spec/point27.json --specs spec/w27.json --out w27/s/$p --budget $(( left - 60 )); rc=$?; [ $rc = 0 ] || exit $rc
  ln -sfn ../s/$p w27/$p/s; nice python3 code/agg481.py w27/$p w27/s/$p w27/agg/$p.npz > /dev/null || exit 1; rm -f w27/$p/h*.npy w27/$p/r[0-9]*.npy w27/$p/seed_*.npy w27/$p/g*.npy
  nice python3 code/test27.py predict w27/agg w27/pred.json w27/pred.md > /dev/null && echo "$(date -u +%FT%TZ) predictions after part $p: $(sha256sum w27/pred.json | cut -c1-16)" | tee -a w27/pred.log && cp w27/pred.json w27/pred-$p.json
  echo "$(date -u +%FT%TZ) part $p done, card so far $(( U0 + SECONDS - T0 )) s"
done
exit 0
