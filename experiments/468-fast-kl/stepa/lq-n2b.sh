#!/bin/bash
# lq-n2b.sh quarter|ROUND|draw|judge (labq step, resumable): the 2B loop started from D1, PREREG-A.md part B.  exit 75 = time is up, again; 6 = 1.3 card-h used
. /hero/q27/w481/code/env481.sh; D=n; r=$1; PY="python3 -W ignore"; LIM=4680; U0=$(cat $D/card.sec 2>/dev/null || echo 0); trap 'echo $(( U0 + SECONDS )) > $D/card.sec' EXIT
left() { [ $(( U0 + SECONDS )) -lt $LIM ] || { echo "card budget used"; exit 6; }; [ $SECONDS -lt 1300 ] || exit 75; }; left
fin() { python3 -c "import json; print(json.load(open('n/end.json'))['final'])"; }
case $r in
quarter) $PY code/quarter498.py || exit 1; touch $D/QUARTER;;
0|1|2|3)
  [ -e $D/end.json ] && { echo "the loop has ended before round $r"; touch $D/step$r.done; exit 0; }
  [ -e $D/price.json ] || cp dial/price.json $D/price.json
  [ -e $D/mixes.json ] || python3 -c "import json; json.dump({'maps':{'L0':json.load(open('/hero/q27/w480/maps/final480.json'))['maps']['D1-2.5']}},open('n/mixes.json','w'))"
  python3 code/src498.py a L$r $D/src-L$r.json || exit 1; f=; [ $r = 3 ] && f=--kl-only
  for p in own-agent own-tools text; do o=$D/p$r-$p.npz; [ -e $o ] && continue; left; $PY code/dial2c.py $o --docs $D/$p.jsonl --map $D/mixes.json:L$r --src $D/src-L$r.json --budget $(( 1450 - SECONDS )) $f || exit $?; done
  python3 code/step498.py $r $D; rc=$?; [ $rc = 0 ] || [ $rc = 5 ] || exit 1; echo "$(date -u +%FT%TZ) step $r rc=$rc $(sha256sum $D/mixes.json | cut -c1-16)" >> $D/steps.log; touch $D/step$r.done;;
draw) F=$(fin); for m in L0 $F; do [ -e $D/src-$m-b.json ] && continue; left; BUDGET=$(( 1400 - SECONDS )) $PY code/src498.py b $m $D/draw-$m $D/src-$m-b.json || exit $?; done; touch $D/DRAW;;
judge) F=$(fin); [ -e $D/arms.json ] || $PY - $F $(( (LIM - U0 - 1100) / 210 )) <<'P'
import json, sys
f, x = sys.argv[1], int(sys.argv[2]); J = lambda p: json.load(open(p)); A = [{"name": "D1-a", "src": J("n/src-L0.json")}, {"name": "N-a", "src": J(f"n/src-{f}.json")}, {"name": "D1-b", "src": J("n/src-L0-b.json")}, {"name": "N-b", "src": J(f"n/src-{f}-b.json")}]; A = [a for a in A if f != "L0" or a["name"][0] == "D"]; A += [a for a in J("ts/arms-base.json") if a["name"] in ("U-a", "U-b")] if x >= 2 or f == "L0" else []; json.dump(A, open("n/arms.json", "w")); print([a["name"] for a in A])
P
  BUDGET=1350 $PY code/pos481.py $D/arms.json $D/JT.jsonl $D/pos || exit $?; touch $D/DONE;;
*) exit 2;; esac
