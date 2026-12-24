set -e
W=/hero/q27/w481; cd $W; head -n 6 g/G.jsonl > smoke/G6.jsonl; rm -rf smoke/klg smoke/partial
python3 -W ignore code/klg481.py smoke/A spec/frozen.json,spec/reenc.json root,root-none,root-swj,x464-r0013,p0120-s1 smoke/klg --docs smoke/G6.jsonl
python3 - <<P
import json; j=json.load(open("spec/partial.json")); json.dump([j[0]]+[x for x in j if x["name"] in ("p0120-s1.L0-8","p0120-s1.whole")], open("smoke/partial.json","w"))
P
python3 -W ignore code/partial481.py smoke/partial smoke/partial.json --budget 150
