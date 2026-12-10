#!/usr/bin/env python3
"""w328: manifests for the identity checks. mkmanifests.py OUTDIR BASE.rad DONOR_COPY.rad DONOR_MIX.rad
  OUTDIR/identity.man  base BASE, every weight of BASE from DONOR_COPY (a byte copy of BASE): the served model must equal BASE.
  OUTDIR/mix.man       base BASE, the quantised trunk weights of layers 0..15 that differ from DONOR_MIX taken from it (a real mix);
  OUTDIR/mix.radmix    the same lines in radmix's mixfile syntax (radmix OUT.rad BASE.rad mix.radmix writes the container).
Weights are read with rad214.py (w308/tools)."""
import re, sys
sys.path.insert(0, "/data/w308/tools")
import rad214
out, base, dcopy, dmix = sys.argv[1:5]
b, m = rad214.Rad(base), rad214.Rad(dmix)
with open(out + "/identity.man", "w") as f:
    f.write(f"base {base}\n")
    for n in b.entries: f.write(f"{n} {dcopy}\n")
mix = []
for n, e in b.entries.items():
    mm = re.match(r"blk\.(\d+)\.", n)
    if not mm or int(mm.group(1)) >= 16 or n not in m.entries: continue
    x = m.entries[n]
    if x.shape == e.shape and (x.scheme, x.transform) != (e.scheme, e.transform): mix.append(n)
with open(out + "/mix.man", "w") as f, open(out + "/mix.radmix", "w") as g:
    f.write(f"base {base}\n")
    for n in mix: f.write(f"{n} {dmix}\n"); g.write(f"{n} {dmix}\n")
print("identity:", len(b.entries), "weights; mix:", len(mix), "weights from", dmix)
