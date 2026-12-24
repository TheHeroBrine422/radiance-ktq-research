#!/usr/bin/env python3
"""jump27.py pack|read (box2) -- reads of the one jump map (map27.json) and of DW with w480's reader, containers' recipe and settings (lad27.py; #467), in own containers (/hero/q27/w481/jump).  Rules: PREREG-JUMP.md.
  pack   no card: two containers, every weight checked against the store
  read   dx (600 texts): DW, jump; then the own-* judge packs in one read each, only if the 0.4 card-h allow it.  Finished reads are skipped; exit 75 = labq asks for the card
Per scored position: rows-<arm>-<set>.npz (kl, top1, doc)."""
import atexit, hashlib, json, os, subprocess, sys, time
import numpy as np
T0 = time.time(); W = "/hero/q27/w480"; S = "/hero/q27/w481/jump"; C = f"{W}/code27"; os.makedirs(S, exist_ok=True); sys.path[:0] = [C, f"{W}/tools/kl", f"{W}/tools/price"]; J = lambda p: json.load(open(p)); STORE = "/hero/q27/w385/store/final-k%03d"; BASE = "/hero/q27/rel-v3-vram/vram/qwen3.8-27b-exl3-v3-2.50bpw.rad"; LIMIT = 1400
import pack27
MAP = {"DW": {k: float(v) for k, v in J(f"{W}/data27/mapDW.json").items()}, "J": J(f"{S}/map27.json")["map"]}; sha = lambda m: hashlib.sha256(json.dumps(sorted(m.items())).encode()).hexdigest(); assert sha(MAP["J"]) == J(f"{S}/map27.json")["rates_sha256"] and sha(MAP["DW"]) == J(f"{S}/map27.json")["DW_rates_sha256"]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
if sys.argv[1] == "pack":
    from ktquant_price import units as U
    un = U.from_model("/data/q27/models/qwen38-27b-bf16"); assert U.total_bytes(un, MAP["J"]) == U.total_bytes(un, MAP["DW"]), "bytes"
    for a, m in MAP.items():
        x = pack27.Pack(BASE, STORE, f"{S}/{a}.rad").apply(m); assert x["trunk_bytes"] == U.total_bytes(un, m) + 2 * 5120 * 64, x; log(a, x); json.dump(m, open(f"{S}/{a}.map.json", "w")); subprocess.run([sys.executable, f"{C}/pack27.py", "verify", f"{S}/{a}.rad", STORE, f"{S}/{a}.map.json"], check=True)
    open(f"{S}/PACKED", "w").close(); sys.exit(0)
from ktquant_kl import golden, readers, report  # noqa: E402
used = float(open(f"{S}/card.sec").read()) if os.path.exists(f"{S}/card.sec") else 0.0; atexit.register(lambda: open(f"{S}/card.sec", "w").write(f"{used + time.time() - T0:.0f}")); readers.target_sha = lambda p: hashlib.sha256(open(p, "rb").read(2 ** 24)).hexdigest(); own = J(f"{S}/own.json"); Q = "/hero/q27/queue/ext/gold"
def sl(g, d=None): return golden.Slice(golden.Golden(g, genmask=f"{g}/gen.u8.model"), d)
SETS = {"dx": lambda: [("text", sl(f"{W}/gold27/dx/golden"))], "own": lambda: [("own-tools", sl(f"{Q}/tset2", own["own-tools"])), ("own-agent", sl(f"{Q}/tset1", own["own-agent"]))]}
R = readers.RadianceReader("/hero/q27/w463/sdk2120/bin/radiance", home="/hero/q27/w474/home-rel075", kv="bf16", max_seqs=4, work=f"{S}/work4", timeout=1300, log=log, settings=["memory.host-headroom-mib=8192", "num-speculative-tokens=0"])
for s, mk in SETS.items():
    todo = [a for a in ("DW", "J") if not os.path.exists(f"{S}/rows-{a}-{s}.npz")]
    if s == "own" and len(todo) == 2 and used + time.time() - T0 + 2 * 190 > LIMIT: log("the packs do not fit the card limit any more"); open(f"{S}/OWN.skipped", "w").close(); break
    if not todo: continue
    names, slices = zip(*mk())
    for a in todo:
        if os.path.exists(os.environ.get("LABQ_YIELD", "/nonexistent")): sys.exit(75)
        if used + time.time() - T0 > LIMIT: log("card limit"); sys.exit(6)
        t = time.time(); rec = R.read(f"{S}/{a}.rad", list(slices), mix=f"{a}-2.5-{s}"); rows = np.fromfile(f"{S}/work4/report.json.rows", np.float32).reshape(-1, 4); K, P, D, G = [], [], [], []; n = 0; ids = []
        for g, (nm, x, rg) in enumerate(zip(names, slices, R._view[1][1])):
            for i, (lo, hi), m in zip(x.docs, rg, x.masks): r = rows[lo:hi][m]; K.append(r[:, 0]); P.append(r[:, 3] > .5); D.append(np.full(len(r), n)); G.append(nm); ids.append(str(x.g.docs[i].get("id") or f"{nm}:{i}")); n += 1
        for nm, q in zip(names, rec): q["rates_sha256"] = sha(MAP[a]); report.write(f"{S}/{a}-{nm}.json", q)
        k = np.concatenate(K); assert abs(k.astype(float).sum() / sum(q["kl_sum"] for q in rec) - 1) < 1e-6; p = f"{S}/rows-{a}-{s}.npz"; np.savez(p + ".part.npz", kl=k, top1=np.concatenate(P), doc=np.concatenate(D), group=np.array(G), id=np.array(ids)); os.replace(p + ".part.npz", p); log(f"read {a} {s}: {len(ids)} documents, {len(k)} scored rows, {time.time() - t:.0f} s")          # no KL in the log: judged by judge27.py only
open(f"{S}/DONE", "w").close(); log("done")
