"""group-speed.py > group.json -- speed runs after the KL group (same file, so one chain): base, all bf16 and the three roles with the most bytes, draft off and on;
base again at the end (drift)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); W = "/hero/q27/w509"
code = [{"path": "code/" + f, "file": f"{H}/{f}"} for f in ("speed.sh", "bench474s.py", "radpatch.py")]
steps, prev = [], None
for spec in ("off", "on"):
    for name, roles in (("base", "base"), ("allbf", "all"), ("gdp_in", "gdp_in"), ("head", "head"), ("shexp", "shexp"), ("base2", "base")):
        tag = f"{name}-{spec}"
        s = {"name": tag, "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 6, "limit": 20, "timing": True, "outputs": [f"speed/{tag}.done", f"speed/{tag}.jsonl"], "cmd": f"bash code/speed.sh {tag} {roles} {spec}"}
        if prev: s["after"] = [prev]
        else: s["inputs"] = code
        steps.append(s); prev = tag
print(json.dumps({"id": "w509-speed", "owner": "w509", "run": os.environ.get("PI_RUN", "w509"), "note": "#493 decode / prefill time of nemochonk trunk roles in bf16", "class": "normal",
                  "defaults": {"cwd": W, "machine": "box2"}, "steps": steps}, indent=1))
