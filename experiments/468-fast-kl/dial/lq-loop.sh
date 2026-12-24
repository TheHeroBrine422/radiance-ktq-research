#!/bin/bash
# lq-loop.sh ROUND|judge (labq step, resumable): part B of PREREG-LOOP.md, one round (or the judge reads).  Files that exist are skipped; after the loop has ended the later rounds do nothing.  exit 75 = time is up, again; 6 = the loop's 1.5 card-h are used
. /hero/q27/w481/code/env481.sh; D=eq; mkdir -p $D; r=$1; PY="python3 -W ignore"
U0=$(cat $D/card.sec 2>/dev/null || echo 0); trap 'echo $(( U0 + SECONDS )) > $D/card.sec' EXIT
left() { [ $(( U0 + SECONDS )) -lt 5400 ] || { echo "card budget used"; exit 6; }; [ $SECONDS -lt 1260 ] || exit 75; }
if [ $r = judge ]; then [ -e $D/end.json ] || exit 1; left; $PY code/readjb481.py $D $(( 1620 - SECONDS )) || exit $?; touch $D/DONE; exit; fi
[ -e $D/end.json ] && { echo "the loop has ended before round $r"; touch $D/step$r.done; exit 0; }
[ -e $D/price.json ] || cp dial/price.json $D/price.json
[ -e $D/mixes.json ] || python3 -c "import json; un=json.load(open('$D/price.json'))['units']; json.dump({'maps':{'L0':{u['name']:2.5 for u in un}}},open('$D/mixes.json','w'))"
TO=ts/hermes.jsonl:gen2,ts/glaive.jsonl:gen2,ts/own.jsonl:gen2; f=; [ $r = 3 ] && f=--kl-only
pass() { o=$D/$1.npz; [ -e $o ] && return; shift; left; $PY code/dial2c.py $o --budget $(( 1440 - SECONDS )) "$@" || exit $?; }
pass p$r-agentic --docs ts/agentic.jsonl --map $D/mixes.json:L$r $f; pass p$r-tools --docs $TO --map $D/mixes.json:L$r $f; pass p$r-text --docs dial/text.jsonl --map $D/mixes.json:L$r $f
python3 code/step481.py $r $D; rc=$?
if [ $rc = 4 ]; then
  left; [ -e $D/src-b$r.json ] || BUDGET=$(( 1380 - SECONDS )) $PY code/draw481.py $r || exit $?
  pass b0-tools --docs $TO --map $D/mixes.json:L0 --src $D/src-b0.json --kl-only; pass b$r-tools --docs $TO --map $D/mixes.json:L$r --src $D/src-b$r.json --kl-only
  python3 code/step481.py $r $D; rc=$?
fi
[ $rc = 0 ] || [ $rc = 5 ] || exit $rc
echo "$(date -u +%FT%TZ) step $r rc=$rc $(sha256sum $D/mixes.json | cut -c1-16)" >> $D/steps.log; touch $D/step$r.done
