set -e
W=/hero/q27/w481; cd $W; rm -rf smoke; mkdir smoke
python3 -W ignore code/store481.py smoke/A --docs g/G.jsonl --limit 6
python3 -W ignore code/store481.py smoke/B --docs g/G.jsonl --limit 6 --level /data/w436/enc/root --scales scales/w464/root.safetensors
python3 - <<P
import json
F={s["name"]:s for s in json.load(open("spec/frozen.json"))+json.load(open("spec/reenc.json"))}
json.dump([F[n] for n in ("root-none","root-swj","fz-b000-g300","x464-r0013","p0120-s1","dial-gu-300")],open("smoke/spec.json","w"))
P
time python3 -W ignore code/s481.py smoke/A smoke/spec.json smoke/sA
time python3 -W ignore code/s481.py smoke/B smoke/spec.json smoke/sB
