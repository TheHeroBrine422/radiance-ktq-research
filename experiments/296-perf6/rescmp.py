#!/usr/bin/env python3
"""w301 rescmp.py RES.tsv SPILL.json [RADISA.json] -- libr4d/isa/res.sh's per-kernel table (the build's .hip.o objects) against spillelf.py's metadata read of the
built .so files (SPILL.json: {so: [kernel rows]}): every .so kernel must have a res.sh row with the same name and the same VGPR count, scratch and spill count
(res.sh's spill column = VGPR + SGPR spills). With a radisa report (check-all json) also its REGISTER_SPILL rows (its own compile of each TU) against res.sh.
Prints counts and every disagreement."""
import collections, json, os, re, sys


def res_rows(p):
    rows = collections.defaultdict(list)
    for line in open(p).read().splitlines()[1:]:
        s = line.split("\t")
        rows[s[7]].append((int(s[0]), int(s[3]), int(s[4])))   # vgpr, scratch, spill
    return rows


def main():
    R = res_rows(sys.argv[1])
    S = json.load(open(sys.argv[2]))
    n = bad = 0
    miss = []
    for so, ks in S.items():
        for k in ks:
            name = k.get("name") or k.get("symbol")
            t = (k.get("vgpr_count", 0), k.get("private_segment_fixed_size", 0), k.get("vgpr_spill_count", 0) + k.get("sgpr_spill_count", 0))
            n += 1
            if t not in R.get(name, []):
                bad += 1
                miss.append((so, name[:110], t, R.get(name)))
    print(f"res.sh rows {sum(len(v) for v in R.values())} ({len(R)} names); metadata-read kernels {n}; without a matching res.sh row: {bad}")
    for m in miss[:20]:
        print("  MISMATCH", m)
    rs = sum(1 for v in R.values() for t in v if t[2])
    print(f"res.sh rows with spill > 0: {rs}; with scratch > 0: {sum(1 for v in R.values() for t in v if t[1])}")
    if len(sys.argv) > 3:
        rad = {}
        for f in json.load(open(sys.argv[3]))["files"]:
            for k in f.get("kernels", []):
                for x in k["findings"]:
                    if x["rule"] == "REGISTER_SPILL":
                        m = re.match(r"(\d+) VGPR / (\d+) SGPR spills to scratch \((\d+) bytes", x["message"])
                        rad[(os.path.basename(f["input"]), k["name"])] = (int(m.group(1)) + int(m.group(2)), int(m.group(3)), x["message"])
        agree = dis = 0
        for (fn, name), (sp, by, msg) in sorted(rad.items()):
            if any(t[2] == sp for t in R.get(name, [])):
                agree += 1
            else:
                dis += 1
                print("  RADISA-vs-res.sh", fn, name[:100], "radisa spills", sp, "res.sh", R.get(name))
        # kernels res.sh says spill but radisa has no REGISTER_SPILL (within the files radisa compiled)
        rnames = {name for (_, name) in rad}
        only = [(name[:100], t) for name, v in R.items() for t in v if t[2] and name not in rnames]
        print(f"radisa REGISTER_SPILL rows {len(rad)}: spill count agrees with a res.sh row {agree}, disagrees {dis}; res.sh spilling kernels radisa has no spill row for: {len(only)}")
        for o in only[:12]:
            print("  RES-ONLY", o)


main()
