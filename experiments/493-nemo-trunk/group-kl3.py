"""group-kl3.py -- writes group-kl3.json and arms.txt: a start test of every arm, then the reads and speed runs, each depending on the start test only."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); W = "/hero/q27/w509"
KEPTN = "/hero/q27/w463/models/nemochonk-nano-95b/nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad"
PLUG = W + "/plug/home"
ARMS = [("orig", "base", {"MODEL": KEPTN}), ("base-plug", "base", {"PLUGHOME": PLUG}), ("dffn", "dffn", {"PLUGHOME": PLUG})]
ARMS += [(r, r, {}) for r in ("gdp_out", "attn_qkv", "attn_out", "latent")]
ARMS += [("floor16n-n", "base", {"MODEL": "/hero/q27/w465/rad/ref.rad", "BATCH": "16"}), ("floor16t-t", "all", {"BATCH": "16"})]
open(H + "/arms.txt", "w").write("".join(f"{n} {r} " + " ".join(f"{k}={v}" for k, v in e.items()) + "\n" for n, r, e in ARMS))
steps = [{"name": "starttest", "cards": 2, "vram_gb": 31, "ram_gb": 30, "disk_gb": 70, "minutes": 10, "limit": 30, "outputs": ["start/summary.txt"], "cmd": "bash code/starttest.sh"}]
for n, r, e in ARMS:
    slow = e.get("BATCH") == "16"
    steps.append({"name": n, "after": ["starttest"], "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 12 if slow else 4, "limit": 30 if slow else 20, "env": e, "outputs": [f"kl/{n}.done"], "cmd": f"bash code/kl.sh {n} {r}"})
for spec in ("off", "on"):
    for name, roles in (("base", "base"), ("allbf", "all"), ("gdp_in", "gdp_in"), ("head", "head"), ("shexp", "shexp"), ("base2", "base")):
        tag = f"{name}-{spec}"
        steps.append({"name": tag, "after": ["starttest"], "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 5, "limit": 20, "timing": True, "outputs": [f"speed/{tag}.done", f"speed/{tag}.jsonl"], "cmd": f"bash code/speed.sh {tag} {roles} {spec}"})
json.dump({"id": "w509-kl3", "owner": "w509", "run": "79f8ed38", "note": "#493 start test, remaining trunk-role KL reads, 16-token floors, speed", "class": "normal",
           "defaults": {"cwd": W, "machine": "box2"}, "steps": steps}, open(H + "/group-kl3.json", "w"), indent=1)
