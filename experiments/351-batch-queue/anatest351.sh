#!/bin/bash
# anatest351.sh (w351, box2 CPU) -- end-to-end test of ana351.py's decision paths on a scratch root /tmp/w351test built from w349's real R-rot / R-wide / P12
# runs and reads (stand-ins: chatmon = the LC-A 4k monitor file): 9 grid cells (B2H aborted), --events / --final / --seedpick / --best / frontier. Writes only /tmp.
set -eu
T=/tmp/w351test; rm -rf $T; mkdir -p $T/runs $T/reads $T/rows $T/ana; S=/data/q27/w349; R=/data/q27/w343
i=0
for c in B1L B1M B1H B2L B2M B2H B3L B3M B3H; do
  src=(Rrot Rwide Rrot Rwide Rrot Rwide Rrot Rwide Rrot); s=${src[$i]}; i=$((i+1))
  mkdir -p $T/runs/$c; cp $S/runs/$s/fixed.jsonl $T/runs/$c/; cp $S/runs/$s/mon349-lcA4k.jsonl $T/runs/$c/mon351-chatmon.jsonl; cp $S/runs/$s/mon349-lcA4k.jsonl $T/runs/$c/
  echo "{\"K\": $(( (i-1)/3*2 > 0 ? (i-1)/3*2 : 1 )), \"lr\": 2.5e-05, \"level\": \"/data/q27/w214/lv/2.50/trunk\", \"seed\": 1000, \"extra\": []}" > $T/runs/$c/spec351.json
  if [ $c = B2H ]; then echo '{"status": "aborted"}' > $T/runs/$c/END351.json; echo aborted > $T/ana/$c.final; continue; fi
  echo '{"status": "done"}' > $T/runs/$c/END351.json
  ln -s $S/reads/$s $T/reads/$c-2.84e+06; ln -s $S/reads/$s $T/reads/$c-raw-1.4e+06
  ln -s $R/rows/w349-$s-lcA.npz $T/rows/w351-$c-2.84e+06-lcA.npz
done
ln -s $R/rows/ctl8k-lcA.npz $T/rows/ctl8k-lcA.npz; ln -s $R/rows/P12-lcA.npz $T/rows/w351-base-lcA.npz      # P12 rows stand in for shipped's (test only)
PYI="/data/q27/venv/bin/python -I"; A=/data/q27/w351/code/experiments/351-batch-queue/ana351.py
for c in B1L B1M B1H B2L B2M B3L B3M B3H; do W351_ROOT=$T W351_ROWS=$T/rows $PYI $A --events $c-2.84e+06 --final $c --seedpick --best > /dev/null; done
echo "== events"; cat $T/events.log | cut -c1-420
echo "== seedpick"; cat $T/seedpick.json | head -5; echo "== best"; python3 -c "import json; z=json.load(open('$T/best.json')); print(z['best_end'], z['top2'], z['at_end'])"
echo "== frontier"; head -8 $T/ana/frontier.md | cut -c1-300; echo "== curves"; head -5 $T/ana/curves.md | cut -c1-300
