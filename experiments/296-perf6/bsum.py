#!/usr/bin/env python3
"""w286 bsum.py TAG [NAMES...] -- summarise data/bench/TAG-NAME-K<rate>-r<round>.txt (bench_twopass output): per build, rate, mode and M the
median over rounds of the 27B layer mean (48 GDN : 16 attention, us) -> ms a token (x 64 layers), the per-shape medians, and the digests
(identical across rounds and, for a bit-exact change, across builds). Prints markdown; --json FILE writes the medians."""
import glob, json, os, re, statistics, sys

def load(tag):
    d = os.environ.get("BENCHDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bench")
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"{tag}-*-K*-r*.txt"))):
        m = re.match(rf"{re.escape(tag)}-(.+)-K([0-9.]+)-r(\d+)\.txt$", os.path.basename(f))
        name, rate, rnd = m.group(1), m.group(2), int(m.group(3))
        for line in open(f):
            s = line.split()
            if len(s) >= 9 and s[1].isdigit() and s[8] == "y":
                key = (name, rate, s[4], int(s[3]))
                e = out.setdefault(key, {"shapes": {}, "layer": [], "fnv": {}})
                e["shapes"].setdefault(s[0], []).append(float(s[5]))
                e["fnv"].setdefault(s[0], set()).add(s[9])
            lm = re.match(r"layer M\s+(\d+) (\S+)\s*: GDN\s+([0-9.]+) us, attention\s+([0-9.]+) us, mean .*?([0-9.]+) us", line)
            if lm:
                key = (name, rate, lm.group(2), int(lm.group(1)))
                out.setdefault(key, {"shapes": {}, "layer": [], "fnv": {}})["layer"].append(float(lm.group(5)))
    return out

def main():
    a = sys.argv[1:]
    js = None
    if "--json" in a:
        i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
    tag, names = a[0], a[1:]
    D = load(tag)
    names = names or sorted({k[0] for k in D})
    rates = sorted({k[1] for k in D}, key=float)
    cells = sorted({(k[2], k[3]) for k in D}, key=lambda x: (x[0], x[1]))
    res = {}
    print(f"## {tag}: ms a token (27B trunk GEMVs, 64 layers x the 48 : 16 layer mean; median of rounds)\n")
    print("| K | " + " | ".join(f"{n} {md} M{M}" for md, M in cells for n in names) + " |")
    print("|---" * (1 + len(cells) * len(names)) + "|")
    for r in rates:
        row = []
        for md, M in cells:
            for n in names:
                e = D.get((n, r, md, M))
                v = statistics.median(e["layer"]) * 64 / 1000 if e and e["layer"] else None
                res.setdefault(n, {}).setdefault(r, {})[f"{md}{M}"] = v
                row.append(f"{v:.3f}" if v else "-")
        print(f"| {r} | " + " | ".join(row) + " |")
    # digests: within a build across rounds, and across builds
    bad, diff = [], []
    for (n, r, md, M), e in D.items():
        for sh, fs in e["fnv"].items():
            if len(fs) > 1: bad.append((n, r, md, M, sh))
    if len(names) > 1:
        for (n, r, md, M), e in D.items():
            if n != names[0]: continue
            for o in names[1:]:
                e2 = D.get((o, r, md, M))
                if not e2: continue
                for sh, fs in e["fnv"].items():
                    if e2["fnv"].get(sh) != fs: diff.append((o, r, md, M, sh))
    print(f"\ndigests unstable across rounds: {len(bad)} {bad[:5]}")
    if len(names) > 1: print(f"digests differing from {names[0]}: {len(diff)} {sorted(diff)[:12]}")
    if js:
        json.dump({"tag": tag, "ms_token": res,
                   "shapes_us": {f"{k[0]}|K{k[1]}|{k[2]}{k[3]}": {s: statistics.median(v) for s, v in e["shapes"].items()} for k, e in D.items()}},
                  open(js, "w"), indent=1, sort_keys=True)

main()
