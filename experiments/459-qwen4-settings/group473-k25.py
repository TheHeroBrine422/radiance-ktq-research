import json
W = "/hero/q27/w473"; PY = "/data/q27/venv/bin/python"; steps = []
def step(name, cmd, minutes, after=(), card=True, outputs=(), **kw):
    s = {"name": name, "cmd": "set -e -o pipefail; cd " + W + "; " + cmd, "minutes": minutes, "limit": max(2 * minutes, minutes + 15), "after": list(after), "outputs": list(outputs)}
    if not card: s.update(cards=0, vram_gb=0, cores=16, ram_gb=24)
    s.update(kw); steps.append(s)
def read(var, name, arm="on-0-0_0_0"): return f'ARM={arm} bash code/readv473.sh 2.5 "{var}" {name}'
def rm(var): return f"rm -f rad/K2.5-{var}.rad rad/K2.5-{var}.rad.done rad/K2.5-{var}.rad.codes-ok rad/K2.5-{var}.arm"
def conv(var, after): step(f"conv-{var}", f"{PY} code/mkrad473.py 2.5 {var}", 8, after, card=False, disk_gb=55, outputs=[f"rad/K2.5-{var}.rad.done"])
def enc(var, ranges, minutes):
    prev = "check"
    for a, z in ranges:
        n = f"enc-{var}-{a}"; step(n, f"bash code/gu473.sh 2.5 {var} {a}-{z}", minutes, [prev], resume=True, disk_gb=10, outputs=[f"enc/var-{var}/stats-K2.5/layer-{z:02d}.jsonl"]); prev = n
    return prev
# the lead's refit split, seed 0 codes
arms = {"offx": "offx-0-0_0_0", "offr": "offr-0-0_0_0", "offg": "offg-0-0_0_0"}
step("split", "; ".join(read("", a, a) for a in arms.values()), 7, outputs=[f"reads/K2.5-{a}.ok" for a in arms.values()], ram_gb=32, vram_gb=28)
step("check", f"bash code/gu473.sh 2.5 base0 0; {PY} code/gucheck473.py {W} base0 2.5 0 plain | tee enc/var-base0/check.txt; bash code/gu473.sh 2.5 sign0 0; {PY} code/gucheck473.py {W} sign0 2.5 0 sign | tee enc/var-sign0/check0.txt", 9, outputs=["enc/var-base0/check.txt", "enc/var-sign0/check0.txt"])
step("free-k4", "rm -f rad/K4.rad rad/K4.rad.done rad/K4.rad.codes-ok rad/K4.arm", 1, card=False)
e = enc("base1", [(0, 13), (14, 27), (28, 39)], 22); conv("base1", [e, "free-k4"])
step("read-base1", read("base1", "base-s1") + "; " + read("base1", "base-s1-offg", "offg-0-0_0_0") + "; " + rm("base1"), 6, ["conv-base1"], outputs=["reads/K2.5-base-s1.ok", "reads/K2.5-base-s1-offg.ok"], ram_gb=32, vram_gb=28)
step("speed-base", 'bash code/speed473.sh 2.5 "" base-K2.5', 9, ["split"], timing=True, card_=None, outputs=["speed/base-K2.5.ok"], ram_gb=32, vram_gb=28)
e = enc("sign0", [(0, 19), (20, 39)], 20); conv("sign0", [e, "read-base1"])
step("read-sign0", read("sign0", "sign-s0"), 4, ["conv-sign0"], outputs=["reads/K2.5-sign-s0.ok"], ram_gb=32, vram_gb=28)
step("speed-sign0", "bash code/speed473.sh 2.5 sign0 sign-K2.5 sign-K2.5-ssuh0; " + rm("sign0"), 16, ["read-sign0"], timing=True, outputs=["speed/sign-K2.5.ok", "speed/sign-K2.5-ssuh0.ok"], ram_gb=32, vram_gb=28)
e = enc("sign1", [(0, 19), (20, 39)], 20); conv("sign1", [e, "speed-sign0"])
step("read-sign1", read("sign1", "sign-s1") + "; " + rm("sign1"), 4, ["conv-sign1"], outputs=["reads/K2.5-sign-s1.ok"], ram_gb=32, vram_gb=28)
for s in steps:
    s.pop("card_", None)
    if s.get("timing"): s["card"] = 1
json.dump({"id": "w473-k25", "owner": "w473", "run": "w473", "class": "normal", "note": "459: refit split + shared_suh=sign at K 2.5",
           "defaults": {"cwd": W, "vram_gb": 24, "ram_gb": 24, "machine": "box2"}, "steps": steps}, open("/tmp/w473/g2.json", "w"), indent=1)
print(len(steps), sum(s["minutes"] for s in steps if s.get("cards", 1)), "card-min")
