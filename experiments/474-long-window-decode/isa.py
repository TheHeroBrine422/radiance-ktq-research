#!/usr/bin/env python3
# isa.py DIR base v1 v2 ...: per serving kernel (GEMV T 1 / 8, nt decode form, nt_i8, wdec8; unchained) the heaviest basic block of the K loop: VALU, buffer loads and the
# kernel's whole VALU count, VGPRs, scratch, against the base variant. DIR/<v>.o are w487_variant.hip objects.
import re, subprocess, sys, collections, os
B = "/opt/rocm/llvm/bin/"; D = sys.argv[1]; vs = sys.argv[2:]
def load(v):
    co = f"{D}/{v}.co"
    if not os.path.exists(co):
        subprocess.run([B + "llvm-objcopy", "--dump-section", f".hip_fatbin={co}.fb", f"{D}/{v}.o"], check=True)
        t = subprocess.run([B + "clang-offload-bundler", "--list", "--type=o", f"--input={co}.fb"], capture_output=True, text=True).stdout.split(); t = [x for x in t if "gfx1201" in x][0]
        subprocess.run([B + "clang-offload-bundler", "--unbundle", "--type=o", f"--input={co}.fb", f"--targets={t}", f"--output={co}"], check=True); os.remove(co + ".fb")
    md = subprocess.run([B + "llvm-readelf", "--notes", co], capture_output=True, text=True).stdout; meta = {}; cur = {}
    for l in md.splitlines():
        m = re.match(r"\s+(?:- )?\.(\w+):\s+(\S+)", l)
        if not m: continue
        if m[1] in ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size", "sgpr_spill_count"): cur[m[1]] = int(m[2])
        if m[1] == "symbol": cur["s"] = m[2].strip("'")[:-3]
        if m[1] == "wavefront_size": meta[cur.get("s")] = cur; cur = {}
    K = {}; k = None
    p = subprocess.Popen([B + "llvm-objdump", "-d", "--no-show-raw-insn", "--symbolize-operands", co], stdout=subprocess.PIPE, text=True)
    for l in p.stdout:
        m = re.match(r"^(?:[0-9a-f]+ )?<(\w+)>:", l)
        if m:
            if re.match(r"L\d+$", m[1]): K[k].append(collections.Counter()) if k else None
            else: k = m[1]; K[k] = [collections.Counter()]
            continue
        m = re.match(r"^\s+([a-z]\w+)", l)
        if m and k: K[k][-1][m[1]] += 1
    names = [n for n in K if n in meta]; dem = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
    return {d: (K[n], meta[n]) for n, d in zip(names, dem)}
A = {v: load(v) for v in vs}
val = lambda c: sum(n for o, n in c.items() if o.startswith("v_") and not o.startswith("v_nop")); mem = lambda c: sum(n for o, n in c.items() if o.startswith("buffer_load") or o.startswith("global_load"))
bad = {v: sum(1 for b, m in A[v].values() if m.get("vgpr_spill_count", 0) or m.get("private_segment_fixed_size", 0) or m.get("sgpr_spill_count", 0)) for v in vs}
print("kernels / with spills or scratch:", {v: (len(A[v]), bad[v]) for v in vs})
rx = re.compile(os.environ.get("RX", r"Unchained"))
for d in sorted(A[vs[0]]):
    if not rx.search(d) or "RateRef" in d: continue
    s = re.sub(r"\(.*", "", re.sub(r"\((?:int|bool|unsigned int)\)|R4dUnchained|__device_stub__|void ", "", d)); o = []
    for v in vs:
        if d not in A[v]: continue
        b, m = A[v][d]; h = max(b, key=val); o.append(f"{v} {val(h)}v {mem(h)}m / {sum(map(val, b))}v r{m['vgpr_count']}")
    print(s[:100], "|", " | ".join(o))
