"""group-kl.py > group.json -- the labq group of the KL reads; steps form one chain because every arm rewrites the same file."""
import glob, json, os
H = os.path.dirname(os.path.abspath(__file__))
W = "/hero/q27/w509"
code = [{"path": "code/" + f, "file": f"{H}/{f}"} for f in ("radpatch.py", "kl.sh", "prep.sh", "subref.py")]
steps = [{"name": "build", "cards": 0, "cores": 2, "ram_gb": 4, "disk_gb": 67, "minutes": 10, "inputs": code, "outputs": ["arms.rad", "arms.rad.map.json", "kl/kl240.jsonl"],
          "cmd": f"bash code/prep.sh && python3 -I code/radpatch.py build /hero/q27/w463/models/nemochonk-nano-95b/*.rad /hero/q27/w465/rad/ref.rad {W}/arms.rad && python3 -I code/radpatch.py arm {W}/arms.rad base"}]
prev = "build"
def read(name, roles, record=False):
    global prev
    steps.append({"name": name, "cards": 2, "vram_gb": 31, "ram_gb": 30, "minutes": 6, "limit": 20, "after": [prev], "outputs": [f"kl/{name}.done", f"kl/{name}.n.json.rows"],
                  "cmd": f"bash code/kl.sh {name} {roles}" + (" record" if record else "")})
    prev = name
read("allbf", "all", True)
read("base", "base")
read("aa", "all")
for r in ("gdp_in", "head", "shexp", "dffn", "gdp_out", "attn_qkv", "attn_out", "latent"): read(r, r)
print(json.dumps({"id": "w509-kl", "owner": "w509", "run": os.environ.get("PI_RUN", "w509"), "note": "#493 KL of nemochonk trunk roles in bf16", "class": "normal",
                  "defaults": {"cwd": W, "machine": "box2"}, "steps": steps}, indent=1))
