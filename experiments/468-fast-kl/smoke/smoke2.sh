set -e
W=/hero/q27/w481; cd $W; rm -rf smoke2; mkdir smoke2
echo '{"name":"point","stack":["/data/w436/enc/root"],"scales":"/hero/q27/w481/scales/w464/root.safetensors"}' > smoke2/pt.json
python3 -W ignore code/stream481.py smoke2/B --model /data/w436/model --docs g/G.jsonl --limit 6 --k 2 --point smoke2/pt.json --specs smoke/spec.json --out smoke2/sB
python3 -W ignore code/stream481.py smoke2/A --model /data/w436/model --docs g/G.jsonl --limit 6 --k 2 --specs smoke/spec.json --out smoke2/sA
nice python3 code/agg481.py smoke2/B smoke2/sB smoke2/aggB.npz > /dev/null; nice python3 code/agg481.py smoke2/A smoke2/sA smoke2/aggA.npz > /dev/null
sed 's#w481/smoke/#w481/smoke2/#' code/look.py > smoke2/look.py; python3 smoke2/look.py
python3 - <<P
import json; json.dump(json.load(open("g27/specs.json"))[:3], open("smoke2/spec27.json","w"))
P
timeout 170 python3 -W ignore code/stream481.py smoke2/A27 --model /data/q27/models/qwen38-27b-bf16 --docs g27/G.jsonl --limit 4 --k 1 --specs smoke2/spec27.json --out smoke2/s27
