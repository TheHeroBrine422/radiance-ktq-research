#!/usr/bin/env python3
"""readjb481.py DIR BUDGET (box2, one card): PREREG-LOOP.md's judge reads on w480's J with w480's reader: the loop's final mix (LF-a), its second draw (LF-b), and the second draws of DM and DT -> DIR/reads/<arm>.json"""
import json, os, sys, time
sys.dont_write_bytecode = True; T0 = time.time(); W = "/hero/q27/w480"; sys.path.insert(0, f"{W}/tools/kl")
from ktquant_kl import golden, readers, report  # noqa: E402
D, B = sys.argv[1], float(sys.argv[2]); un = json.load(open(f"{D}/price.json"))["units"]; M = json.load(open(f"{W}/maps/final480.json"))["maps"]; dm = json.load(open("dial/maps.json"))["maps"]; fin = json.load(open(f"{D}/end.json"))["final"]; LF = json.load(open(f"{D}/mixes.json"))["maps"][fin]; s1 = {"U-2.5-s1": M["U-2.5"], "M2-2.5-s1": M["M2-2.5"], "C2-2.5-s1": M["C2-2.5"]}
def src(m, b):
    o, c = {}, 0
    for u in un:
        l = next((l for l, q in s1.items() if q[u["name"]] == m[u["name"]]), None) if b else None; c += u["numel"] * bool(l); o.update({k: f"{W}/levels/{l}" if l else f"{W}/levels/K{m[u['name']]:g}" for k in u["keys"]})
    if b: print(f"seed-1 codes for {100 * c / sum(u['numel'] for u in un):.0f} % of the weights")
    return o
arms = {"LF-a": (LF, 0), "LF-b": (LF, 1), "DM-b": (dm["DM-2.5"], 1), "DT-b": (dm["DT-2.5"], 1)}; os.makedirs(f"{D}/reads", exist_ok=True); todo = [a for a in arms if (fin != "L0" or a[:2] != "LF") and not os.path.exists(f"{D}/reads/{a}.json")]
if todo:
    J = golden.Slice(golden.Golden(f"{W}/data/J")); R = readers.VjpReader("/data/w436/model", vjp=f"{W}/tools/vjp", devices="cuda:0")
    for a in todo:
        if time.time() - T0 > B - 200: sys.exit(75)
        r = R.read(f"{W}/levels/K2.5", [J], mix=a, sources=src(*arms[a]))[0]; report.write(f"{D}/reads/{a}.json", r); print("read", a, r["swaps"], "swaps", f"{r['timing']['total_s']:.0f}s", flush=True)
