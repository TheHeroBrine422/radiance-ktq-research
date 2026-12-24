#!/bin/bash
# lq-a27.sh test|U|DW (labq step, resumable): step A on the 27B, PREREG-A.md part A.  exit 75 = time is up, again; 6 = 1.0 card-h used
. /hero/q27/w481/code/env481.sh; PY="python3 -W ignore"; U0=$(cat a27/card.sec 2>/dev/null || echo 0); trap 'echo $(( U0 + SECONDS )) > a27/card.sec' EXIT; [ $U0 -lt 3600 ] || { echo "card budget used"; exit 6; }
case $1 in
test) $PY - <<'P'
import json
D = [json.loads(l) for l in open("ts/hermes.jsonl")]; D = sorted(D, key=lambda d: len(d["tokens"]))[:5]; open("a27/t.jsonl", "w").writelines(json.dumps(dict(d, gen=d["gen2"])) + "\n" for d in D); un = json.load(open("dial/price.json"))["units"]; json.dump({u["name"]: 2.5 for u in un}, open("a27/t-map.json", "w"))
P
  $PY code/dial27.py a27/t.npz --docs a27/t.jsonl --map a27/t-map.json --units dial/price.json --levels '/hero/q27/w480/levels/K{K}' --work a27/wt --model /data/w436/model --seg 6 || exit $?
  $PY code/cmp2b.py a27/t.npz eq/p0-tools.npz && touch a27/TEST.ok;;
U|DW) [ -e a27/TEST.ok ] || exit 1; m=/hero/q27/w480/data27/map$1.json; $PY code/dial27.py a27/$1.npz --docs a27/$1.jsonl --map $m --units w27/units27.json --levels '/hero/q27/w385/store/final-k{C}' --work a27/w$1 --budget 1500;;
*) exit 2;; esac
