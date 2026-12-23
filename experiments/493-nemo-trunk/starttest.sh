#!/bin/bash
# starttest.sh -- make the second arm container and the one-document reference, then start every planned arm once. start/NAME.ok or start/NAME.fail.
set -u
W=/hero/q27/w509; K=$W/kl; mkdir -p $W/start
[ -e $K/ref1/kld.json ] || python3 -I $W/code/subref.py $K/ref240 $K/ref1 1
[ -e $W/arms2.rad.map.json ] || { cp $W/arms.rad $W/arms2.rad && cp $W/arms.rad.map.json $W/arms2.rad.map.json; } || exit 1
while read name roles env; do
  [ -e $W/start/$name.ok ] || [ -e $W/start/$name.fail ] && continue
  env TEST=1 $env timeout 180 bash $W/code/kl.sh $name $roles > $W/start/$name.out 2>&1 || echo "start test timed out or script error" > $W/start/$name.fail
done < $W/code/arms.txt
for f in $W/start/*.ok $W/start/*.fail; do [ -e $f ] && echo "$(basename $f): $(head -c 300 $f)"; done > $W/start/summary.txt; cat $W/start/summary.txt
