#!/usr/bin/env python3
"""w409: radiance's RADROWS1 activation-row samples (RADIANCE_CALIB_ROWS=N, rows.r<rank>.<stem>.bin) -> ktquant's `swj_acts=DIR` files
(DIR/<stem>.safetensors, one tensor "acts" [rows, k], dtype as radiance stored it: BF16 / F16 / F32).
Same layout as `ktquant calib-rows` (ktquant-w387 internal/radrows), in Python so it runs where the rows are, with numpy only.

python3 rows2swjacts.py ROWS_DIR OUT_DIR [--suffix .post_attention.input] [--max-rows N] [--layers LO:HI]

Keeps the stems ending in --suffix (swj's input: the MLP input = post_attention_layernorm output; "-" keeps every stem). A stem recorded by two ranks
is refused (column parts of one input, not more rows); a rotated-domain file (domain != 0) is refused. Rows keep the reservoir-slot order (any
prefix is a uniform sample). The "acts" entry has no nested object (the plugin's reader reads to the first '}' after it) and the metadata comes after it."""
import argparse, json, os, re, struct, sys
import numpy as np

HEADER = 64
DT = {0: ("F16", 2), 1: ("BF16", 2), 2: ("F32", 4)}


def read_header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        b = f.read(HEADER)
    if len(b) < HEADER or b[:8] != b"RADROWS1":
        raise ValueError("not a RADROWS1 file")
    k, rank, stored, seen, domain, dtype, seed = struct.unpack("<IIQQIIQ", b[8:48])
    if k == 0 or dtype not in DT:
        raise ValueError(f"bad header (k {k}, dtype {dtype})")
    want = HEADER + stored * k * DT[dtype][1]
    if size != want:
        raise ValueError(f"size {size}, header says {stored} rows of {k} ({want} bytes)")
    return dict(k=k, rank=rank, stored=stored, seen=seen, domain=domain, dtype=dtype, seed=seed)


def write_acts(path, h, rows_path, max_rows=0):
    name, es = DT[h["dtype"]]
    n = h["stored"] if not max_rows else min(h["stored"], max_rows)
    nbytes = n * h["k"] * es
    meta = {"source": "radiance RADIANCE_CALIB_ROWS", "rows_file": os.path.basename(rows_path), "rank": str(h["rank"]),
            "stored": str(h["stored"]), "seen": str(h["seen"]), "seed": str(h["seed"]), "kept": str(n)}
    hdr = json.dumps({"acts": {"dtype": name, "shape": [n, h["k"]], "data_offsets": [0, nbytes]}, "__metadata__": meta}, separators=(",", ":")).encode()
    hdr += b" " * (-len(hdr) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as out, open(rows_path, "rb") as src:
        out.write(struct.pack("<Q", len(hdr))); out.write(hdr)
        src.seek(HEADER)
        left = nbytes
        while left:
            c = src.read(min(left, 64 << 20))
            if not c: raise IOError("short read " + rows_path)
            out.write(c); left -= len(c)
    os.replace(tmp, path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows_dir"); ap.add_argument("out_dir")
    ap.add_argument("--suffix", default=".post_attention.input")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--layers", default="", help="LO:HI, keep model.language_model.layers.L stems with LO <= L < HI")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split(":")) if a.layers else (0, 10**9)
    by = {}
    for f in sorted(os.listdir(a.rows_dir)):
        m = re.match(r"^rows\.r(\d+)\.(.+)\.bin$", f)
        if not m: continue
        stem = m.group(2)
        if a.suffix != "-" and not stem.endswith(a.suffix): continue
        ml = re.search(r"layers\.(\d+)\.", stem)
        if ml and not (lo <= int(ml.group(1)) < hi): continue
        by.setdefault(stem, []).append(f)
    if not by: sys.exit(f"no rows.r<rank>.<stem>.bin ending in {a.suffix!r} in {a.rows_dir}")
    os.makedirs(a.out_dir, exist_ok=True)
    for stem in sorted(by):
        fs = by[stem]
        if len(fs) > 1: sys.exit(f"{stem} was recorded by {len(fs)} ranks ({', '.join(fs)}): column parts of one input, not more rows")
        p = os.path.join(a.rows_dir, fs[0]); h = read_header(p)
        if h["domain"] != 0: sys.exit(f"{fs[0]}: rows are in the Hadamard-{h['domain']} domain; swj needs the model's own activation")
        n = write_acts(os.path.join(a.out_dir, stem + ".safetensors"), h, p, a.max_rows)
        print(json.dumps({"stem": stem, "k": h["k"], "rows": n, "stored": h["stored"], "seen": h["seen"], "rank": h["rank"], "dtype": DT[h["dtype"]][0]}), flush=True)


if __name__ == "__main__":
    main()
