"""group-kl2.py > group.json -- the rest after w509-kl stopped at dffn: identity checks, the other roles, noise floors, speed. One chain (every arm rewrites arms.rad)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); W = "/hero/q27/w509"
KEPTN = "/hero/q27/w463/models/nemochonk-nano-95b/nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad"
PLUG = W + "/plug/home"     # nemochonk_ktq with probe.diff, else w463's home-main
code = [{"path": "code/" + f, "file": f"{H}/{f}"} for f in ("kl.sh", "speed.sh", "radpatch.py", "bench474s.py")]
steps = []
def add(s):
    if steps: s["after"] = [steps[-1]["name"]]
    else: s["inputs"] = code
    steps.append(s)
def read(name, roles, **env):
    add({"name": name, "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 4, "limit": 20, "env": env, "outputs": [f"kl/{name}.done"], "cmd": f"bash code/kl.sh {name} {roles}"})
read("orig", "base", MODEL=KEPTN)
read("base-plug", "base", PLUGHOME=PLUG)
read("dffn", "dffn", PLUGHOME=PLUG)
for r in ("gdp_out", "attn_qkv", "attn_out", "latent"): read(r, r)
for b in (2048, 512):
    read(f"floor{b}n-n", "base", MODEL="/hero/q27/w465/rad/ref.rad", BATCH=str(b))
    read(f"floor{b}t-t", "all", BATCH=str(b))
for spec in ("off", "on"):
    for name, roles in (("base", "base"), ("allbf", "all"), ("gdp_in", "gdp_in"), ("head", "head"), ("shexp", "shexp"), ("base2", "base")):
        tag = f"{name}-{spec}"
        add({"name": tag, "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 5, "limit": 20, "timing": True, "outputs": [f"speed/{tag}.done", f"speed/{tag}.jsonl"], "cmd": f"bash code/speed.sh {tag} {roles} {spec}"})
print(json.dumps({"id": "w509-kl2", "owner": "w509", "run": os.environ.get("PI_RUN", "w509"), "note": "#493 rest of the trunk-role KL reads, floors, speed", "class": "normal",
                  "defaults": {"cwd": W, "machine": "box2"}, "steps": steps}, indent=1))
