#!/usr/bin/env python3
"""w300 spillelf.py OUT_JSON PLUGIN.so... -- VGPR / SGPR spills and scratch of every gfx12 kernel in the plugins' device code objects, read from
the code objects' AMDGPU metadata notes (no recompiling): the .hip_fatbin section -> each clang offload bundle (plain or compressed CCOB) ->
clang-offload-bundler --unbundle (gfx1201) -> llvm-readelf --notes -> per kernel .vgpr_count / .vgpr_spill_count / .sgpr_spill_count /
.private_segment_fixed_size. Prints a summary (kernels, spilling kernels by name) and writes every kernel's row to OUT_JSON."""
import json, os, re, struct, subprocess, sys, tempfile

LLVM = "/opt/rocm/lib/llvm/bin"
TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1201"
MAGIC, CCOB = b"__CLANG_OFFLOAD_BUNDLE__", b"CCOB"


def blobs(fat):
    """(offset, bytes) of every offload bundle in the section: plain bundles are sized by their entries, compressed ones by their header."""
    out, i = [], 0
    while True:
        a, b = fat.find(MAGIC, i), fat.find(CCOB, i)
        cands = [x for x in (a, b) if x >= 0]
        if not cands:
            return out
        j = min(cands)
        if j == a:
            n = struct.unpack_from("<Q", fat, j + 24)[0]
            p, end = j + 32, j + 32
            for _ in range(n):
                off, size, tl = struct.unpack_from("<QQQ", fat, p)
                p += 24 + tl
                end = max(end, j + off + size)
            out.append((j, fat[j:end])); i = end
        else:
            ver = struct.unpack_from("<H", fat, j + 4)[0]
            if ver >= 3:   # v3: u64 total size
                total = struct.unpack_from("<Q", fat, j + 8)[0]
            else:          # v2: u32 total size
                total = struct.unpack_from("<I", fat, j + 8)[0]
            out.append((j, fat[j:j + total])); i = j + max(total, 4)


def kernels(co_path):
    """The amdhsa.kernels entries of one code object's metadata note: a kernel starts at each '- .' line at the list's own indent."""
    txt = subprocess.run([f"{LLVM}/llvm-readelf", "--notes", co_path], capture_output=True, text=True).stdout
    rows, cur, ind, on = [], None, None, False
    for line in txt.splitlines():
        if line.strip().startswith("amdhsa.kernels:"):
            on, ind = True, None; continue
        if not on:
            continue
        if re.match(r"^\S", line) or line.strip().startswith("amdhsa.") or line.strip() == "...":
            on = False; continue
        m = re.match(r"^(\s*)(- )?\.(\w+):\s*(.*)$", line)
        if not m:
            continue
        sp, dash, k, v = len(m.group(1)), m.group(2), m.group(3), m.group(4).strip()
        if dash and (ind is None or sp == ind):
            ind = sp; cur = {}; rows.append(cur)
        if cur is None or sp > ind + 2:
            continue
        if k in ("name", "symbol"):
            cur.setdefault(k, v)
        elif k in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size", "group_segment_fixed_size"):
            cur[k] = int(v)
    return rows


def main():
    out_json, sos = sys.argv[1], sys.argv[2:]
    allrows = {}
    with tempfile.TemporaryDirectory() as td:
        for so in sos:
            fat_path = os.path.join(td, "fat.bin")
            r = subprocess.run([f"{LLVM}/llvm-objcopy", "--dump-section", f".hip_fatbin={fat_path}", so, os.path.join(td, "junk")],
                               capture_output=True)
            if r.returncode != 0:   # no device code (host-only plugins such as libavx.so)
                print(f"{os.path.basename(so)}: no .hip_fatbin"); continue
            fat = open(fat_path, "rb").read()
            rows = []
            for n, (off, b) in enumerate(blobs(fat)):
                bp, cp = os.path.join(td, f"b{n}"), os.path.join(td, f"c{n}.co")
                open(bp, "wb").write(b)
                r = subprocess.run([f"{LLVM}/clang-offload-bundler", "--type=o", "--unbundle", f"--input={bp}", f"--output={cp}",
                                    f"--targets={TARGET}", "--allow-missing-bundles"], capture_output=True, text=True)
                if r.returncode != 0 or not os.path.exists(cp) or os.path.getsize(cp) == 0:
                    continue
                rows += kernels(cp)
            allrows[os.path.basename(so)] = rows
            nk = len(rows)
            sp = [r for r in rows if r.get("vgpr_spill_count", 0) or r.get("sgpr_spill_count", 0)]
            scr = [r for r in rows if r.get("private_segment_fixed_size", 0)]
            print(f"{os.path.basename(so)}: {nk} kernels | VGPR max {max([r.get('vgpr_count', 0) for r in rows] or [0])} | "
                  f"spilling (VGPR or SGPR) {len(sp)} | scratch > 0 {len(scr)}")
            for r in sp:
                print(f"  SPILL {r.get('vgpr_spill_count', 0)} vgpr / {r.get('sgpr_spill_count', 0)} sgpr, {r.get('vgpr_count')} VGPRs, "
                      f"scratch {r.get('private_segment_fixed_size', 0)} B: {r.get('name', r.get('symbol'))}")
    json.dump(allrows, open(out_json, "w"), indent=0)


if __name__ == "__main__":
    main()
