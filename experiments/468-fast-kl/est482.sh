#!/bin/bash
# est482.sh (box2, inside take481.sh; ~50 s of card a level): F estimates of the kept w482 levels at the bf16 point (store A).  Then on the VM: est482.py.
cd /hero/q27/w481; python3 - <<'P'
import json, os
json.dump([{"name": n, "stack": [f"/hero/q27/w481/keep/{n}"]} for n in sorted(os.listdir("keep")) if not n.endswith(".part")], open("spec/w482.json", "w"))
P
python3 -W ignore code/s481.py store/A spec/w482.json s/A482 --budget 1200 && nice python3 code/agg481.py store/A s/A482 aggA482.npz
