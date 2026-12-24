#!/usr/bin/env python3
"""readj481.py MAPS.json OUTDIR (box2, one card): w480's judge slice J with w480's own reader and levels (all read only) for U-2.5 (identity check) and the dial's maps -> OUTDIR/<ARM>.json.  read480.py with another output directory."""
import json, os, sys, time
sys.dont_write_bytecode = True; T0 = time.time(); W = "/hero/q27/w480"; sys.path.insert(0, f"{W}/tools/kl")
from ktquant_kl import golden, readers, report  # noqa: E402
maps = json.load(open(sys.argv[1]))["maps"]; out = sys.argv[2]; os.makedirs(out, exist_ok=True); units = {u["name"]: u for u in json.load(open(f"{W}/state/M/state.json"))["units"]}; maps = {"U-2.5": {n: 2.5 for n in units}, **maps}; todo = [a for a in maps if not os.path.exists(f"{out}/{a}.json")]
if todo:
    J = golden.Slice(golden.Golden(f"{W}/data/J")); R = readers.VjpReader("/data/w436/model", vjp=f"{W}/tools/vjp", devices="cuda:0")
    for a in todo:
        if time.time() - T0 > 1000: sys.exit(3)
        assert set(maps[a]) == set(units); r = R.read(f"{W}/levels/K2.5", [J], mix=a, sources={k: f"{W}/levels/K{maps[a][n]:g}" for n, u in units.items() for k in u["keys"]})[0]; report.write(f"{out}/{a}.json", r); print("read", a, r["swaps"], "swaps", f"{r['timing']['total_s']:.0f}s", flush=True)
        if a == "U-2.5":
            x, y = ({d["i"]: d["kl_sum"] for d in json.load(open(p))["docs"]} for p in (f"{out}/U-2.5.json", f"{W}/reads/J/U-2.5.json")); e = abs(sum(x.values()) / sum(y.values()) - 1); print("U-2.5 against the stored read: relative difference", e, "largest document", max(abs(x[i] / y[i] - 1) for i in y), flush=True)
            if e > 1e-5: sys.exit(1)
print("READS DONE")
