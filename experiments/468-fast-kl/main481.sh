#!/bin/bash
# main481.sh (box2, one card, inside take481.sh): the 2B part, step by step, <= ~23 min a call; every step skips what exists.  exit 0 = all done, 3 = call again
W=/hero/q27/w481; cd $W; T0=$SECONDS; LIM=${LIM:-1320}; left() { echo $(( LIM - (SECONDS - T0) )); }; PY="python3 -W ignore"
[ -e store/A/rows.json ] || $PY code/store481.py store/A --docs g/G.jsonl,g/GT.jsonl || exit 1
[ $(left) -gt 420 ] || exit 3
[ -e store/B/rows.json ] || $PY code/store481.py store/B --docs g/G.jsonl,g/GT.jsonl --level /data/w436/enc/root --scales scales/w464/root.safetensors || exit 1
ev() { [ $(left) -gt 120 ] || exit 3; $PY code/s481.py store/$1 spec/$2.json s/$1 --budget $(( $(left) - 60 )); rc=$?; [ $rc = 0 ] || exit $rc; }
ev A reenc; ev B frozen
[ $(left) -gt 120 ] || exit 3
N=root,root-none,root-swj,fz-b000-g050,fz-b000-g100,fz-b000-g150,fz-b000-g300,fz-b150,e0001-fz,e0054-fz,x464-r0013,x464-r0018,x464-r0019,x464-r0020,x464-r0023,x464-r0009,x464-r0016,x464-r0017,dial-attn-300,dial-down-300,dial-gdn-300,dial-gu-300,p0120-s1,p0120-s2,p0120-s3,p0001-s1,e0035-s1
$PY code/klg481.py store/A spec/frozen.json,spec/reenc.json $N klg --docs g/G.jsonl,g/GT.jsonl --budget $(( $(left) - 60 )); rc=$?; [ $rc = 0 ] || exit $rc
[ $(left) -gt 120 ] || exit 3
$PY code/partial481.py partial spec/partial.json --budget $(( $(left) - 60 )); rc=$?; [ $rc = 0 ] || exit $rc
ev A frozen; ev B reenc; exit 0
