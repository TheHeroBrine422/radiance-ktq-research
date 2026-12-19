#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""proxy437.py ENC_DIR OUT.json [ARM ...] (w437, INDEX #423, box2 CPU) -- per tensor the tool's own error records of each arm (ENC_DIR/ARM/<key>/tool.jsonl):
proxy_record = E_in (tr(E H_in E^T) / tr(W H_in W^T), the decoded record), proxy_2s = E_out-weighted (tr(E^T H_in E H_out) normalised, diagonal H_out),
seconds; plus whether two arms' records are byte-identical (md5 of record / suh / svh).  Output {arm: {key: {...}}}."""
import hashlib, json, os, sys


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:12] if os.path.exists(p) else None


def main():
    enc, out = sys.argv[1], sys.argv[2]
    arms = sys.argv[3:] or sorted(d for d in os.listdir(enc) if os.path.isdir(f"{enc}/{d}"))
    res = {}
    for arm in arms:
        res[arm] = {}
        for key in sorted(os.listdir(f"{enc}/{arm}")):
            d = f"{enc}/{arm}/{key}"
            if not os.path.exists(f"{d}/done"): continue
            rec = sec = None
            for ln in open(f"{d}/tool.jsonl"):
                if not ln.startswith("{"): continue
                j = json.loads(ln)
                if "proxy_record" in j: rec = j
                if "batch_of" in j: sec = j["sec"]
            Ks = "%g" % rec["K"]
            res[arm][key] = {"K": rec["K"], "e_in": rec["proxy_record"], "e_out": rec["proxy_2s"], "g_scale": rec["g_scale"], "sec": sec["quantize"] if sec else None,
                             "md5": [md5(f"{d}/r.k{Ks}.{x}") for x in ("record.u32", "suh.f16", "svh.f16")]}
    json.dump(res, open(out + ".part", "w")); os.replace(out + ".part", out)
    print({a: len(v) for a, v in res.items()})


if __name__ == "__main__":
    main()
